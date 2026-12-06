from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

if TYPE_CHECKING:
    import pystac

from awards.common import const
from awards.common.intervals import CompositeInterval, get_composite_frequency_by_str
from awards.compute.composite import count_observations, medoid_composite
from awards.compute.deg_tile import deg_tile_overlap_medoid, deg_tile_overlap_obs
from awards.compute.device import load_run_yaml, resolve_device
from awards.compute.gap_fill import linear_gap_fill
from awards.compute.hls_preprocess import decode_hls_fmask, is_hls_thermal_band, mask_hls_band
from awards.compute.vi import DEFAULT_VI_NAMES
from awards.io.reader import RasterGrid, read_raster_stack
from awards.io.stac_discovery import SceneRecord, discover_local_hls, normalize_mgrs_tile
from awards.pipelines.common import (
    build_interval_window,
    build_tile_warp_luts,
    check_existing_pipeline_outputs,
    compute_and_write_metric_cogs,
    compute_vi_cubes,
    finalize_stac_catalog,
    resolve_utm_tile_filter,
    resolve_vi_plan,
    scene_interval_for_record,
    write_composite_cogs_and_stac,
)

logger = logging.getLogger(__name__)

DEFAULT_HLS_BANDS: tuple[str, ...] = tuple(const.HLS_SR_BAND_STR_LIST)

SENSOR_BAND_ASSET: dict[str, dict[str, str]] = {
    "L30": dict(const.HLS_L30_BAND_DICT),
    "S30": dict(const.HLS_S30_BAND_DICT),
}


@dataclass(frozen=True)
class HlsPipelineResult:
    """Summary of outputs and timings produced by ``run_hls_pipeline``."""

    deg_tile: str
    frequency: str
    target_intervals: tuple[CompositeInterval, ...]
    processed_intervals: tuple[CompositeInterval, ...]
    bands: tuple[str, ...]
    vis: tuple[str, ...]
    metric_names: tuple[str, ...]
    device: str
    dst_grid: RasterGrid
    composite_cogs: dict[str, dict[str, Path]] = field(default_factory=dict)
    metric_cogs: dict[str, Path] = field(default_factory=dict)
    stac_catalog: Path | None = None
    timings_sec: dict[str, float] = field(default_factory=dict)


def resolve_hls_bands(bands: Sequence[str], sensors: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize logical HLS band names against the requested sensors."""
    allowed: dict[str, str] = {}
    for sensor in sensors:
        for canonical in SENSOR_BAND_ASSET.get(sensor.upper(), {}):
            allowed[canonical.lower()] = canonical
    if not allowed:
        raise ValueError(f"Unsupported HLS sensors: {list(sensors)}")

    canonical_list: list[str] = []
    seen: set[str] = set()
    for raw in bands:
        key = str(raw).strip().lower()
        canon = allowed.get(key)
        if canon is None:
            raise ValueError(
                f"Unsupported HLS band {raw!r} for sensors {list(sensors)}; expected one of {sorted(set(allowed.values()))}."
            )
        if canon not in seen:
            seen.add(canon)
            canonical_list.append(canon)
    if not canonical_list:
        raise ValueError("bands must not be empty.")
    return tuple(canonical_list)


def resolve_hls_band_asset(rec: SceneRecord, band_name: str) -> str | None:
    asset_key = SENSOR_BAND_ASSET.get(rec.sensor.upper(), {}).get(band_name)
    if asset_key is None:
        return None
    if asset_key in rec.assets:
        return rec.assets[asset_key]
    low = asset_key.lower()
    for k, v in rec.assets.items():
        if k.lower() == low:
            return v
    return None


def run_hls_pipeline(
    deg_tile: str,
    start: str | int,
    end: str | int,
    indir: str | Path | None = None,
    outdir: str | Path = "./hls_out",
    *,
    scenes: Sequence[SceneRecord] | None = None,
    utm_tiles: Sequence[str] | None = None,
    tile_join_csv: str | Path | None = None,
    ref_shp: str | Path | None = None,
    bounds: Sequence[float] | None = None,
    frequency: str = "1w",
    resolution: float = 0.00025,
    bands: Sequence[str] = DEFAULT_HLS_BANDS,
    vi_list: Sequence[str] = DEFAULT_VI_NAMES,
    vi_rank_band: str | None = "NDVI",
    metrics_bands: Sequence[str] | None = None,
    sensors: Sequence[str] = ("L30", "S30"),
    device: str | torch.device = "auto",
    compile_mode: str | None = None,
    fill_empty_intervals: bool = False,
    write_composites: bool = True,
    write_metrics: bool = True,
    write_obs_counts: bool = True,
    write_stac: bool = True,
    compress: str = "ZSTD",
    zstd_level: int = 3,
    blocksize: int = 512,
    validate_cog: bool = False,
    cache_dir: str | Path | None = None,
    tile_chunk_rows: int = 1024,
    max_workers: int = 8,
    overwrite: bool = True,
    collection_id: str = "awards-hls-ard",
) -> HlsPipelineResult:
    """Run the fused HLS (L30+S30) ARD pipeline from raw granules to ZSTD COGs and STAC 1.0."""
    t0_total = time.perf_counter()
    timings: dict[str, float] = {}

    deg_tile_u = deg_tile.strip().upper()
    out_root = Path(outdir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(device)
    comp_freq = get_composite_frequency_by_str(frequency)
    start_intv, end_intv, target_intvs, all_intvs = build_interval_window(start, end, comp_freq)
    all_intv_set = set(all_intvs)
    all_years = sorted({i.year for i in all_intvs})

    sensor_set = {s.upper() for s in sensors}
    band_tuple = resolve_hls_bands(bands, sensors)
    vi_tuple, vi_rank_canon, vi_compute_tuple = resolve_vi_plan(vi_list, vi_rank_band, write_metrics=write_metrics)

    # 1. Discover HLS granules and bin into (interval, utm_tile)
    t_stage = time.perf_counter()
    resolved_utm_tiles = resolve_utm_tile_filter(deg_tile_u, utm_tiles, tile_join_csv)

    if scenes is not None:
        discovered = [
            rec
            for rec in scenes
            if rec.sensor.upper() in sensor_set
            and rec.year in all_years
            and (resolved_utm_tiles is None or normalize_mgrs_tile(rec.tile) in resolved_utm_tiles)
        ]
        discovered.sort(key=lambda r: r.sort_key())
    else:
        if indir is None:
            raise ValueError("Specify either 'indir' (local HLS root) or 'scenes' (SceneRecord list).")
        discovered = discover_local_hls(
            indir,
            tiles=resolved_utm_tiles,
            years=all_years,
            sensors=sensors,
        )

    if not discovered:
        raise ValueError(
            f"No HLS scenes found for deg_tile={deg_tile_u} ({start_intv.to_string()}..{end_intv.to_string()})"
        )

    binned: dict[CompositeInterval, dict[str, list[SceneRecord]]] = defaultdict(lambda: defaultdict(list))
    tile_sample_asset: dict[str, str] = {}
    for rec in discovered:
        intv = scene_interval_for_record(rec, comp_freq)
        if intv not in all_intv_set:
            continue
        fmask_href = next((rec.assets[k] for k in ("Fmask", "FMASK", "fmask") if k in rec.assets), None)
        if fmask_href is None:
            logger.warning("Skipping scene without Fmask asset: %s", rec.scene_id)
            continue
        tile_key = normalize_mgrs_tile(rec.tile)
        binned[intv][tile_key].append(rec)
        if tile_key not in tile_sample_asset:
            tile_sample_asset[tile_key] = fmask_href

    if fill_empty_intervals:
        active_intvs = all_intvs
        tgt_active_intvs = target_intvs
    else:
        active_intvs = tuple(i for i in all_intvs if i in binned)
        tgt_active_intvs = tuple(i for i in target_intvs if i in binned)

    if not tgt_active_intvs or not tile_sample_asset:
        raise ValueError(
            f"No scenes matched target intervals {start_intv.to_string()}..{end_intv.to_string()} for {deg_tile_u}."
        )

    ordered_tiles = (
        [t for t in resolved_utm_tiles if t in tile_sample_asset]
        if resolved_utm_tiles is not None
        else sorted(tile_sample_asset)
    )
    timings["discover"] = time.perf_counter() - t_stage

    if not overwrite:
        existing = check_existing_pipeline_outputs(
            out_root=out_root,
            deg_tile_u=deg_tile_u,
            comp_freq=comp_freq,
            start_intv=start_intv,
            end_intv=end_intv,
            tgt_active_intvs=tgt_active_intvs,
            band_names=band_tuple,
            vi_tuple=vi_tuple,
            vi_compute_tuple=vi_compute_tuple,
            vi_rank_canon=vi_rank_canon,
            metrics_bands=metrics_bands,
            use_nnir=True,
            allow_nbar_prefix=False,
            file_prefix="HLS.C30",
            item_prefix="HLS_C30",
            sensor_label="HLS.C30",
            extra_stac_properties=None,
            has_qa=True,
            write_composites=write_composites,
            write_metrics=write_metrics,
            write_obs_counts=write_obs_counts,
            write_stac=write_stac,
            catalog_id="awards-hls",
            collection_id=collection_id,
            stac_title=f"AWARDS HLS ARD ({deg_tile_u})",
            stac_description=f"Fused HLS L30+S30 ZSTD COG composites and 54-band metrics for {deg_tile_u}.",
        )
        if existing is not None:
            dst_grid, emitted_vis, metric_names, composite_cogs, metric_cogs, stac_catalog_path = existing
            timings["total"] = time.perf_counter() - t0_total
            logger.info(
                "Skipping HLS pipeline for %s (%d intervals): all requested outputs already exist (%.2fs)",
                deg_tile_u,
                len(tgt_active_intvs),
                timings["total"],
            )
            return HlsPipelineResult(
                deg_tile=deg_tile_u,
                frequency=comp_freq.name,
                target_intervals=target_intvs,
                processed_intervals=tgt_active_intvs,
                bands=band_tuple,
                vis=emitted_vis,
                metric_names=metric_names,
                device=str(dev),
                dst_grid=dst_grid,
                composite_cogs=composite_cogs,
                metric_cogs=metric_cogs,
                stac_catalog=stac_catalog_path,
                timings_sec=timings,
            )

    # 2. Build/load cached StaticWarpLUT per UTM tile
    t_stage = time.perf_counter()
    luts_dev, _tile_src_grids, dst_grid = build_tile_warp_luts(
        ordered_tiles,
        tile_sample_asset,
        deg_tile=deg_tile_u,
        ref_shp=ref_shp,
        bounds=bounds,
        resolution=resolution,
        cache_dir=cache_dir,
        device=dev,
    )
    h_deg, w_deg = dst_grid.shape
    t_active = len(active_intvs)
    timings["warp_lut"] = time.perf_counter() - t_stage

    # 3. Fmask decode, cloud masking, UTM QA-medoid compositing, and degree-tile mosaicking
    t_stage = time.perf_counter()
    deg_vals: dict[str, torch.Tensor] = {
        b: torch.full((t_active, h_deg, w_deg), const.HLS_NO_DATA, dtype=torch.int16) for b in band_tuple
    }
    deg_doys: dict[str, torch.Tensor] = {
        b: torch.full((t_active, h_deg, w_deg), const.Int16_NoData, dtype=torch.int16) for b in band_tuple
    }
    deg_qas: dict[str, torch.Tensor] = {
        b: torch.full((t_active, h_deg, w_deg), const.UInt8_NoData, dtype=torch.uint8) for b in band_tuple
    }
    deg_all_obs: dict[CompositeInterval, torch.Tensor] = {}
    deg_valid_obs: dict[CompositeInterval, torch.Tensor] = {}
    tgt_set = set(tgt_active_intvs)

    for t_i, intv in enumerate(active_intvs):
        tile_recs_map = binned.get(intv)
        if not tile_recs_map:
            if write_obs_counts and intv in tgt_set:
                deg_all_obs[intv] = torch.full((h_deg, w_deg), const.UInt8_NoData, dtype=torch.uint8)
                deg_valid_obs[intv] = torch.full((h_deg, w_deg), const.UInt8_NoData, dtype=torch.uint8)
            continue

        present_tiles = [t for t in ordered_tiles if t in tile_recs_map]
        cld_by_tile: dict[str, torch.Tensor] = {}
        qa_by_tile: dict[str, torch.Tensor] = {}
        obs_all_tiles: list[torch.Tensor] = []
        obs_val_tiles: list[torch.Tensor] = []
        obs_luts = []

        for tile in present_tiles:
            recs = tile_recs_map[tile]
            fmask_paths = [next(r.assets[k] for k in ("Fmask", "FMASK", "fmask") if k in r.assets) for r in recs]
            fmask_stack, _ = read_raster_stack(
                fmask_paths,
                max_workers=max_workers,
                out_dtype=np.uint8,
                as_torch=True,
                device=dev,
            )
            cld_stack, qa_stack = decode_hls_fmask(fmask_stack)
            cld_by_tile[tile] = cld_stack
            qa_by_tile[tile] = qa_stack
            if write_obs_counts and intv in tgt_set:
                all_obs_t, valid_obs_t = count_observations(cld_stack)
                obs_all_tiles.append(all_obs_t)
                obs_val_tiles.append(valid_obs_t)
                obs_luts.append(luts_dev[tile])

        if write_obs_counts and intv in tgt_set and obs_all_tiles:
            deg_all_obs[intv] = deg_tile_overlap_obs(obs_all_tiles, obs_luts).to("cpu")
            deg_valid_obs[intv] = deg_tile_overlap_obs(obs_val_tiles, obs_luts).to("cpu")

        for band_name in band_tuple:
            utm_v_list: list[torch.Tensor] = []
            utm_d_list: list[torch.Tensor] = []
            utm_q_list: list[torch.Tensor] = []
            band_luts = []

            for tile in present_tiles:
                recs = tile_recs_map[tile]
                cld_full = cld_by_tile[tile]
                qa_full = qa_by_tile[tile]
                b_paths: list[str] = []
                b_indices: list[int] = []
                b_doys: list[int] = []
                for idx_r, rec in enumerate(recs):
                    bp = resolve_hls_band_asset(rec, band_name)
                    if bp is not None:
                        b_paths.append(bp)
                        b_indices.append(idx_r)
                        b_doys.append(rec.doy)
                if not b_paths:
                    continue

                raw_b, _ = read_raster_stack(
                    b_paths,
                    max_workers=max_workers,
                    out_dtype=np.int16,
                    as_torch=True,
                    device=dev,
                )
                cld_b = cld_full[b_indices] if len(b_indices) != len(recs) else cld_full
                qa_b = qa_full[b_indices] if len(b_indices) != len(recs) else qa_full
                masked_b = mask_hls_band(raw_b, cld_b, band_name=band_name, nodata=const.HLS_NO_DATA)
                comp = medoid_composite(
                    masked_b,
                    qa=qa_b,
                    doys=b_doys,
                    invalid_values=(const.HLS_NO_DATA,),
                    nodata=const.HLS_NO_DATA,
                )
                utm_v_list.append(comp.value)
                if comp.meta_doy is not None:
                    utm_d_list.append(comp.meta_doy)
                if comp.meta_qa is not None:
                    utm_q_list.append(comp.meta_qa)
                band_luts.append(luts_dev[tile])

            if not utm_v_list:
                continue

            deg_res = deg_tile_overlap_medoid(
                utm_v_list,
                band_luts,
                utm_doys=utm_d_list,
                utm_qas=utm_q_list,
                invalid_values=(const.HLS_NO_DATA,),
                nodata=const.HLS_NO_DATA,
            )
            deg_vals[band_name][t_i] = deg_res.value.to("cpu")
            if deg_res.meta_doy is not None:
                deg_doys[band_name][t_i] = deg_res.meta_doy.to("cpu")
            if deg_res.meta_qa is not None:
                deg_qas[band_name][t_i] = deg_res.meta_qa.to("cpu")

    luts_dev.clear()
    timings["preprocess_composite_deg_tile"] = time.perf_counter() - t_stage

    # 4. Cross-year exact-DOY QA-aware linear gap filling
    t_stage = time.perf_counter()
    filled_vals: dict[str, torch.Tensor] = {}
    filled_doys: dict[str, torch.Tensor] = {}
    filled_qas: dict[str, torch.Tensor] = {}

    for band_name in band_tuple:
        gf = linear_gap_fill(
            deg_vals.pop(band_name),
            deg_doys.pop(band_name),
            active_intvs,
            meta_idx=None,
            qa=deg_qas.pop(band_name),
            target_intervals=tgt_active_intvs,
            nodata=const.HLS_NO_DATA,
            invalid_values=(const.HLS_NO_DATA,),
            is_thermal=is_hls_thermal_band(band_name),
            tile_chunk_rows=tile_chunk_rows,
            device=dev,
            return_cpu=True,
        )
        filled_vals[band_name] = gf.values
        filled_doys[band_name] = gf.meta_doy
        if gf.meta_qa is not None:
            filled_qas[band_name] = gf.meta_qa

    timings["gap_fill"] = time.perf_counter() - t_stage

    # 5. Vegetation Indices (HLS uses narrow NIR Nnir)
    t_stage = time.perf_counter()
    vi_cubes = compute_vi_cubes(
        filled_vals,
        band_tuple,
        vi_compute_tuple,
        t_tgt=len(tgt_active_intvs),
        h_deg=h_deg,
        w_deg=w_deg,
        nodata=(const.HLS_NO_DATA, const.Int16_NoData),
        use_nnir=True,
        tile_chunk_rows=tile_chunk_rows,
        device=dev,
        compile_mode=compile_mode,
    )
    emitted_vis = tuple(v for v in vi_tuple if v in vi_cubes)
    timings["vi"] = time.perf_counter() - t_stage

    # 6. Write per-interval multi-band ZSTD COGs
    t_stage = time.perf_counter()
    cog_kwargs = dict(
        transform=dst_grid.transform,
        crs=dst_grid.crs_wkt,
        compress=compress,
        zstd_level=zstd_level,
        blocksize=blocksize,
        validate_cog=validate_cog,
        overwrite=overwrite,
    )
    composite_cogs: dict[str, dict[str, Path]] = {}
    stac_items: list[pystac.Item] = []

    if write_composites:
        composite_cogs, comp_items = write_composite_cogs_and_stac(
            out_root=out_root,
            deg_tile_u=deg_tile_u,
            comp_freq=comp_freq,
            tgt_active_intvs=tgt_active_intvs,
            band_names=band_tuple,
            emitted_vis=emitted_vis,
            filled_vals=filled_vals,
            vi_cubes=vi_cubes,
            filled_doys=filled_doys,
            filled_qas=filled_qas,
            deg_all_obs=deg_all_obs,
            deg_valid_obs=deg_valid_obs,
            sr_nodata=const.HLS_NO_DATA,
            file_prefix="HLS.C30",
            item_prefix="HLS_C30",
            sensor_label="HLS.C30",
            extra_stac_properties=None,
            cog_kwargs=cog_kwargs,
            write_obs_counts=write_obs_counts,
            write_stac=write_stac,
            max_workers=max_workers,
        )
        stac_items.extend(comp_items)

    filled_doys.clear()
    filled_qas.clear()
    deg_all_obs.clear()
    deg_valid_obs.clear()
    timings["write_composites"] = time.perf_counter() - t_stage

    # 7. Temporal metrics (streamed per band batch)
    metric_cogs: dict[str, Path] = {}
    metric_names: tuple[str, ...] = ()

    if write_metrics:
        metric_cogs, metric_names, met_item, t_met_comp, t_met_write = compute_and_write_metric_cogs(
            out_root=out_root,
            deg_tile_u=deg_tile_u,
            comp_freq=comp_freq,
            start_intv=start_intv,
            end_intv=end_intv,
            band_names=band_tuple,
            emitted_vis=emitted_vis,
            metrics_bands=metrics_bands,
            filled_vals=filled_vals,
            vi_cubes=vi_cubes,
            vi_rank_canon=vi_rank_canon,
            sr_invalid=(const.HLS_NO_DATA, const.Int16_NoData),
            allow_nbar_prefix=False,
            file_prefix="HLS.C30",
            item_prefix="HLS_C30",
            sensor_label="HLS.C30",
            cog_kwargs=cog_kwargs,
            tile_chunk_rows=tile_chunk_rows,
            device=dev,
            compile_mode=compile_mode,
            write_stac=write_stac,
            max_workers=max_workers,
            overwrite=overwrite,
        )
        if met_item is not None:
            stac_items.append(met_item)
        timings["metrics_compute"] = t_met_comp
        timings["write_metrics"] = t_met_write

    # 8. Write STAC 1.0 catalog
    stac_catalog_path: Path | None = None
    if write_stac and stac_items:
        t_stage = time.perf_counter()
        stac_catalog_path = finalize_stac_catalog(
            out_root / "stac",
            stac_items,
            catalog_id="awards-hls",
            collection_id=collection_id,
            title=f"AWARDS HLS ARD ({deg_tile_u})",
            description=f"Fused HLS L30+S30 ZSTD COG composites and 54-band metrics for {deg_tile_u}.",
        )
        timings["write_stac"] = time.perf_counter() - t_stage

    timings["total"] = time.perf_counter() - t0_total
    logger.info(
        "Completed HLS pipeline for %s (%d intervals, device=%s) in %.2fs",
        deg_tile_u,
        len(tgt_active_intvs),
        dev,
        timings["total"],
    )

    return HlsPipelineResult(
        deg_tile=deg_tile_u,
        frequency=comp_freq.name,
        target_intervals=target_intvs,
        processed_intervals=tgt_active_intvs,
        bands=band_tuple,
        vis=emitted_vis,
        metric_names=metric_names,
        device=str(dev),
        dst_grid=dst_grid,
        composite_cogs=composite_cogs,
        metric_cogs=metric_cogs,
        stac_catalog=stac_catalog_path,
        timings_sec=timings,
    )


def run_hls_from_yaml(yaml_path: str | Path, **overrides: Any) -> HlsPipelineResult:
    """Load flat YAML parameters via ``load_run_yaml`` and invoke ``run_hls_pipeline``."""
    params = load_run_yaml(yaml_path, overrides=overrides)
    return run_hls_pipeline(**params)
