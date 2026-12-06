from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import torch

if TYPE_CHECKING:
    import pystac

from awards.common import const
from awards.common.intervals import CompositeInterval, get_composite_frequency_by_str
from awards.compute.composite import count_observations, medoid_composite
from awards.compute.deg_tile import deg_tile_overlap_medoid, deg_tile_overlap_obs
from awards.compute.device import load_run_yaml, resolve_device
from awards.compute.gap_fill import linear_gap_fill
from awards.compute.s2_brdf import PrecomputedSolar5km, S2_BRDF_PARAMS, apply_s2_brdf_from_5km, prepare_solar_5km
from awards.compute.s2_cloud import build_cloud_masker, resolve_scene_n0400
from awards.compute.s2_preprocess import (
    S2_ALL_SR_BANDS,
    S2AngleGrids5km,
    harmonize_s2_dn,
    parse_s2_angles_xml,
    resample_s2_band,
)
from awards.compute.vi import DEFAULT_VI_NAMES
from awards.io.reader import RasterGrid, read_raster_stack
from awards.io.stac_discovery import SceneRecord, discover_local_s2, normalize_mgrs_tile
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

DEFAULT_S2_BANDS: tuple[str, ...] = S2_ALL_SR_BANDS
S2_NATIVE_10M_BANDS: frozenset[str] = frozenset({"B02", "B03", "B04", "B08"})


@dataclass(frozen=True)
class S2PipelineResult:
    """Summary of outputs and timings produced by ``run_s2_pipeline``."""

    deg_tile: str
    frequency: str
    target_intervals: tuple[CompositeInterval, ...]
    processed_intervals: tuple[CompositeInterval, ...]
    bands: tuple[str, ...]
    vis: tuple[str, ...]
    metric_names: tuple[str, ...]
    cloud_backend: str
    apply_brdf: bool
    device: str
    dst_grid: RasterGrid
    composite_cogs: dict[str, dict[str, Path]] = field(default_factory=dict)
    metric_cogs: dict[str, Path] = field(default_factory=dict)
    stac_catalog: Path | None = None
    timings_sec: dict[str, float] = field(default_factory=dict)


def validate_n0400_option(harmonize_n0400: bool | str | None) -> bool | None:
    if harmonize_n0400 is None:
        return None
    if isinstance(harmonize_n0400, bool):
        return harmonize_n0400
    s = str(harmonize_n0400).strip().lower()
    if s == "auto":
        return None
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"harmonize_n0400 must be 'auto', True, or False, got {harmonize_n0400!r}")


def resolve_s2_bands(bands: Sequence[str], *, apply_brdf: bool) -> tuple[str, ...]:
    """Validate, normalize, and deduplicate requested Sentinel-2 SR bands."""
    allowed = set(S2_BRDF_PARAMS) if apply_brdf else set(S2_ALL_SR_BANDS)
    resolved: list[str] = []
    seen: set[str] = set()
    for b in bands:
        canon = b.strip().upper().removeprefix("NBAR_")
        if canon not in allowed:
            kind = "BRDF-supported Sentinel-2" if apply_brdf else "Sentinel-2 SR"
            raise ValueError(f"Unsupported {kind} band {b!r}; expected one of {sorted(allowed)}.")
        if canon not in seen:
            seen.add(canon)
            resolved.append(canon)
    if not resolved:
        raise ValueError("bands must not be empty.")
    return tuple(resolved)


def run_s2_pipeline(
    deg_tile: str,
    start: str | int,
    end: str | int,
    indir: str | Path | None = None,
    outdir: str | Path = "./s2_out",
    *,
    scenes: Sequence[SceneRecord] | None = None,
    utm_tiles: Sequence[str] | None = None,
    tile_join_csv: str | Path | None = None,
    ref_shp: str | Path | None = None,
    bounds: Sequence[float] | None = None,
    frequency: str = "10d",
    resolution: float = 0.0001,
    bands: Sequence[str] = DEFAULT_S2_BANDS,
    vi_list: Sequence[str] = DEFAULT_VI_NAMES,
    vi_rank_band: str | None = "NDVI",
    metrics_bands: Sequence[str] | None = None,
    cloud_backend: str | Callable[..., Any] = "fmask_scl_union",
    apply_brdf: bool = True,
    harmonize_n0400: bool | str = "auto",
    preserve_signed_sr: bool = True,
    resample_mode: str = "nearest",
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
    collection_id: str = "awards-s2-ard",
) -> S2PipelineResult:
    """Run the fused Sentinel-2 L2A ARD pipeline from raw ``.SAFE`` trees to ZSTD COGs and STAC 1.0."""
    t0_total = time.perf_counter()
    timings: dict[str, float] = {}

    deg_tile_u = deg_tile.strip().upper()
    out_root = Path(outdir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(device)
    comp_freq = get_composite_frequency_by_str(frequency)
    n0400_opt = validate_n0400_option(harmonize_n0400)
    cloud_backend_name, cloud_mask_fn = build_cloud_masker(cloud_backend, apply_n0400=n0400_opt)

    start_intv, end_intv, target_intvs, all_intvs = build_interval_window(start, end, comp_freq)
    all_intv_set = set(all_intvs)
    all_years = sorted({i.year for i in all_intvs})

    raw_bands = resolve_s2_bands(bands, apply_brdf=apply_brdf)
    out_band_names = tuple(f"{const.NBAR_PREFIX}{b}" if apply_brdf else b for b in raw_bands)
    vi_tuple, vi_rank_canon, vi_compute_tuple = resolve_vi_plan(vi_list, vi_rank_band, write_metrics=write_metrics)

    if preserve_signed_sr:
        min_sr = -1000
        sr_invalid: tuple[int, ...] = (const.Int16_NoData,)
    else:
        min_sr = 1
        sr_invalid = (0, const.Int16_NoData)
    max_sr = 10000

    # 1. Discover Sentinel-2 scenes and bin into (interval, utm_tile)
    t_stage = time.perf_counter()
    resolved_utm_tiles = resolve_utm_tile_filter(deg_tile_u, utm_tiles, tile_join_csv)

    if scenes is not None:
        discovered = [
            rec
            for rec in scenes
            if rec.sensor.upper().startswith("S2")
            and rec.year in all_years
            and (resolved_utm_tiles is None or normalize_mgrs_tile(rec.tile) in resolved_utm_tiles)
        ]
        discovered.sort(key=lambda r: r.sort_key())
    else:
        if indir is None:
            raise ValueError("Specify either 'indir' (local .SAFE root) or 'scenes' (SceneRecord list).")
        discovered = discover_local_s2(indir, tiles=resolved_utm_tiles, years=all_years)

    if not discovered:
        raise ValueError(
            f"No Sentinel-2 scenes found for deg_tile={deg_tile_u} ({start_intv.to_string()}..{end_intv.to_string()})"
        )

    need_10m_grid = any(b in S2_NATIVE_10M_BANDS for b in raw_bands)
    binned: dict[CompositeInterval, dict[str, list[SceneRecord]]] = defaultdict(lambda: defaultdict(list))
    tile_ref_asset: dict[str, str] = {}
    for rec in discovered:
        intv = scene_interval_for_record(rec, comp_freq)
        if intv not in all_intv_set:
            continue
        if need_10m_grid:
            ref_href = next((rec.assets[b] for b in ("B02", "B03", "B04", "B08") if b in rec.assets), None)
        else:
            ref_href = None
        if ref_href is None:
            ref_href = next((rec.assets[b] for b in raw_bands if b in rec.assets), None)
        if ref_href is None:
            logger.warning("Skipping scene with no matching SR bands: %s", rec.scene_id)
            continue
        tile_key = normalize_mgrs_tile(rec.tile)
        binned[intv][tile_key].append(rec)
        if tile_key not in tile_ref_asset:
            tile_ref_asset[tile_key] = ref_href

    if fill_empty_intervals:
        active_intvs = all_intvs
        tgt_active_intvs = target_intvs
    else:
        active_intvs = tuple(i for i in all_intvs if i in binned)
        tgt_active_intvs = tuple(i for i in target_intvs if i in binned)

    if not tgt_active_intvs or not tile_ref_asset:
        raise ValueError(
            f"No Sentinel-2 scenes matched target intervals {start_intv.to_string()}..{end_intv.to_string()} "
            f"for {deg_tile_u}."
        )

    ordered_tiles = (
        [t for t in resolved_utm_tiles if t in tile_ref_asset]
        if resolved_utm_tiles is not None
        else sorted(tile_ref_asset)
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
            band_names=out_band_names,
            vi_tuple=vi_tuple,
            vi_compute_tuple=vi_compute_tuple,
            vi_rank_canon=vi_rank_canon,
            metrics_bands=metrics_bands,
            use_nnir=False,
            allow_nbar_prefix=True,
            file_prefix="S2",
            item_prefix="S2",
            sensor_label="S2",
            extra_stac_properties={
                "awards:cloud_backend": cloud_backend_name,
                "awards:brdf_nbar": apply_brdf,
            },
            has_qa=False,
            write_composites=write_composites,
            write_metrics=write_metrics,
            write_obs_counts=write_obs_counts,
            write_stac=write_stac,
            catalog_id="awards-s2",
            collection_id=collection_id,
            stac_title=f"AWARDS Sentinel-2 ARD ({deg_tile_u})",
            stac_description=f"Fused Sentinel-2 NBAR ZSTD COG composites and 54-band metrics for {deg_tile_u}.",
        )
        if existing is not None:
            dst_grid, emitted_vis, metric_names, composite_cogs, metric_cogs, stac_catalog_path = existing
            timings["total"] = time.perf_counter() - t0_total
            logger.info(
                "Skipping Sentinel-2 pipeline for %s (%d intervals): all requested outputs already exist (%.2fs)",
                deg_tile_u,
                len(tgt_active_intvs),
                timings["total"],
            )
            return S2PipelineResult(
                deg_tile=deg_tile_u,
                frequency=comp_freq.name,
                target_intervals=target_intvs,
                processed_intervals=tgt_active_intvs,
                bands=out_band_names,
                vis=emitted_vis,
                metric_names=metric_names,
                cloud_backend=cloud_backend_name,
                apply_brdf=apply_brdf,
                device=str(dev),
                dst_grid=dst_grid,
                composite_cogs=composite_cogs,
                metric_cogs=metric_cogs,
                stac_catalog=stac_catalog_path,
                timings_sec=timings,
            )

    # 2. Build/load cached StaticWarpLUT per UTM tile
    t_stage = time.perf_counter()
    luts_dev, tile_src_grids, dst_grid = build_tile_warp_luts(
        ordered_tiles,
        tile_ref_asset,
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

    # 3. N0400 harmonization, cloud masking, BRDF NBAR, UTM medoid, and degree-tile mosaicking
    t_stage = time.perf_counter()
    deg_vals: dict[str, torch.Tensor] = {
        ob: torch.full((t_active, h_deg, w_deg), const.Int16_NoData, dtype=torch.int16) for ob in out_band_names
    }
    deg_doys: dict[str, torch.Tensor] = {
        ob: torch.full((t_active, h_deg, w_deg), const.Int16_NoData, dtype=torch.int16) for ob in out_band_names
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
        obs_all_tiles: list[torch.Tensor] = []
        obs_val_tiles: list[torch.Tensor] = []
        obs_luts = []

        scene_meta_by_tile: dict[
            str, list[tuple[SceneRecord, bool, S2AngleGrids5km | None, PrecomputedSolar5km | None, torch.Tensor]]
        ] = {}
        for tile in present_tiles:
            src_grid = tile_src_grids[tile]
            target_hw = src_grid.shape
            recs = tile_recs_map[tile]
            tile_entries: list[
                tuple[SceneRecord, bool, S2AngleGrids5km | None, PrecomputedSolar5km | None, torch.Tensor]
            ] = []
            cld_list: list[torch.Tensor] = []

            for rec in recs:
                use_n0400 = resolve_scene_n0400(rec, n0400_opt)
                xml_href = rec.assets.get("MTD_TL")
                angle_grids: S2AngleGrids5km | None = None
                if xml_href is not None and Path(xml_href).is_file():
                    angle_grids = parse_s2_angles_xml(xml_href)
                elif apply_brdf:
                    raise FileNotFoundError(
                        f"Scene {rec.scene_id} has no local MTD_TL.xml required for BRDF NBAR correction."
                    )
                solar_5km = prepare_solar_5km(angle_grids) if (apply_brdf and angle_grids is not None) else None

                cld_t = cloud_mask_fn(
                    rec,
                    target_hw=target_hw,
                    target_grid=src_grid,
                    angle_grids=angle_grids,
                    device=dev,
                )
                tile_entries.append((rec, use_n0400, angle_grids, solar_5km, cld_t))
                cld_list.append(cld_t)

            scene_meta_by_tile[tile] = tile_entries
            if write_obs_counts and intv in tgt_set and cld_list:
                cld_stack = torch.stack(cld_list, dim=0)
                all_o, val_o = count_observations(cld_stack)
                obs_all_tiles.append(all_o)
                obs_val_tiles.append(val_o)
                obs_luts.append(luts_dev[tile])

        if write_obs_counts and intv in tgt_set and obs_all_tiles:
            deg_all_obs[intv] = deg_tile_overlap_obs(obs_all_tiles, obs_luts).to("cpu")
            deg_valid_obs[intv] = deg_tile_overlap_obs(obs_val_tiles, obs_luts).to("cpu")

        for raw_b, out_b in zip(raw_bands, out_band_names):
            utm_v_list: list[torch.Tensor] = []
            utm_d_list: list[torch.Tensor] = []
            band_luts = []

            for tile in present_tiles:
                target_hw = tile_src_grids[tile].shape
                tile_entries = scene_meta_by_tile[tile]
                matched = [
                    (rec, use_n0400, angle_grids, solar_5km, cld_t, rec.assets[raw_b])
                    for rec, use_n0400, angle_grids, solar_5km, cld_t in tile_entries
                    if raw_b in rec.assets
                ]
                if not matched:
                    continue

                raw_stack, _ = read_raster_stack([m[5] for m in matched], max_workers=max_workers)
                b_stack_list: list[torch.Tensor] = []
                b_doys: list[int] = []

                for k_idx, (rec, use_n0400, angle_grids, solar_5km, cld_t, _href) in enumerate(matched):
                    harm_t = harmonize_s2_dn(
                        raw_stack[k_idx],
                        apply_offset=use_n0400,
                        preserve_signed=preserve_signed_sr,
                        raw_nodata=0,
                        out_nodata=const.Int16_NoData,
                        device=dev,
                    )

                    if apply_brdf:
                        if angle_grids is None:
                            raise RuntimeError(f"Missing angle grids for BRDF correction on scene {rec.scene_id}")
                        if harm_t.shape != target_hw:
                            # Apply BRDF at native 20 m before upsampling (4x fewer pixels on 20 m bands).
                            nbar_native = apply_s2_brdf_from_5km(
                                harm_t,
                                raw_b,
                                angle_grids,
                                cloud_mask=None,
                                in_nodata=const.Int16_NoData,
                                out_nodata=const.Int16_NoData,
                                min_valid=None,
                                max_valid=None,
                                tile_chunk_rows=tile_chunk_rows,
                                device=dev,
                                compile_mode=compile_mode,
                                precomputed_solar=solar_5km,
                            )
                            nbar_up = resample_s2_band(
                                nbar_native, target_hw, mode=resample_mode, nodata=const.Int16_NoData
                            )
                            ok = (nbar_up != const.Int16_NoData) & (cld_t == 0) & (nbar_up >= min_sr) & (nbar_up <= max_sr)
                            proc_t = torch.where(ok, nbar_up, const.Int16_NoData)
                        else:
                            proc_t = apply_s2_brdf_from_5km(
                                harm_t,
                                raw_b,
                                angle_grids,
                                cloud_mask=cld_t,
                                in_nodata=const.Int16_NoData,
                                out_nodata=const.Int16_NoData,
                                min_valid=min_sr,
                                max_valid=max_sr,
                                tile_chunk_rows=tile_chunk_rows,
                                device=dev,
                                compile_mode=compile_mode,
                                precomputed_solar=solar_5km,
                            )
                    else:
                        if harm_t.shape != target_hw:
                            harm_t = resample_s2_band(
                                harm_t, target_hw, mode=resample_mode, nodata=const.Int16_NoData
                            )
                        ok = (harm_t != const.Int16_NoData) & (cld_t == 0) & (harm_t >= min_sr) & (harm_t <= max_sr)
                        proc_t = torch.where(ok, harm_t, const.Int16_NoData)

                    b_stack_list.append(proc_t)
                    b_doys.append(rec.doy)

                b_stack = torch.stack(b_stack_list, dim=0)
                comp = medoid_composite(
                    b_stack,
                    qa=None,
                    doys=b_doys,
                    invalid_values=sr_invalid,
                    nodata=const.Int16_NoData,
                )
                utm_v_list.append(comp.value)
                if comp.meta_doy is not None:
                    utm_d_list.append(comp.meta_doy)
                band_luts.append(luts_dev[tile])

            if not utm_v_list:
                continue

            deg_res = deg_tile_overlap_medoid(
                utm_v_list,
                band_luts,
                utm_doys=utm_d_list,
                utm_qas=None,
                invalid_values=sr_invalid,
                nodata=const.Int16_NoData,
            )
            deg_vals[out_b][t_i] = deg_res.value.to("cpu")
            if deg_res.meta_doy is not None:
                deg_doys[out_b][t_i] = deg_res.meta_doy.to("cpu")

    luts_dev.clear()
    timings["preprocess_brdf_composite_deg_tile"] = time.perf_counter() - t_stage

    # 4. Cross-year exact-DOY linear gap fill (non-QA mode)
    t_stage = time.perf_counter()
    filled_vals: dict[str, torch.Tensor] = {}
    filled_doys: dict[str, torch.Tensor] = {}

    for out_b in out_band_names:
        gf = linear_gap_fill(
            deg_vals.pop(out_b),
            deg_doys.pop(out_b),
            active_intvs,
            meta_idx=None,
            qa=None,
            target_intervals=tgt_active_intvs,
            nodata=const.Int16_NoData,
            invalid_values=sr_invalid,
            is_thermal=False,
            min_valid=min_sr,
            max_valid=max_sr,
            tile_chunk_rows=tile_chunk_rows,
            device=dev,
            return_cpu=True,
        )
        filled_vals[out_b] = gf.values
        filled_doys[out_b] = gf.meta_doy

    timings["gap_fill"] = time.perf_counter() - t_stage

    # 5. Vegetation Indices (Sentinel-2 uses broad NIR B08)
    t_stage = time.perf_counter()
    vi_cubes = compute_vi_cubes(
        filled_vals,
        out_band_names,
        vi_compute_tuple,
        t_tgt=len(tgt_active_intvs),
        h_deg=h_deg,
        w_deg=w_deg,
        nodata=sr_invalid,
        use_nnir=False,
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
            band_names=out_band_names,
            emitted_vis=emitted_vis,
            filled_vals=filled_vals,
            vi_cubes=vi_cubes,
            filled_doys=filled_doys,
            filled_qas=None,
            deg_all_obs=deg_all_obs,
            deg_valid_obs=deg_valid_obs,
            sr_nodata=const.Int16_NoData,
            file_prefix="S2",
            item_prefix="S2",
            sensor_label="S2",
            extra_stac_properties={
                "awards:cloud_backend": cloud_backend_name,
                "awards:brdf_nbar": apply_brdf,
            },
            cog_kwargs=cog_kwargs,
            write_obs_counts=write_obs_counts,
            write_stac=write_stac,
            max_workers=max_workers,
        )
        stac_items.extend(comp_items)

    filled_doys.clear()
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
            band_names=out_band_names,
            emitted_vis=emitted_vis,
            metrics_bands=metrics_bands,
            filled_vals=filled_vals,
            vi_cubes=vi_cubes,
            vi_rank_canon=vi_rank_canon,
            sr_invalid=sr_invalid,
            allow_nbar_prefix=True,
            file_prefix="S2",
            item_prefix="S2",
            sensor_label="S2",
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
            catalog_id="awards-s2",
            collection_id=collection_id,
            title=f"AWARDS Sentinel-2 ARD ({deg_tile_u})",
            description=f"Fused Sentinel-2 NBAR ZSTD COG composites and 54-band metrics for {deg_tile_u}.",
        )
        timings["write_stac"] = time.perf_counter() - t_stage

    timings["total"] = time.perf_counter() - t0_total
    logger.info(
        "Completed Sentinel-2 pipeline for %s (%d intervals, cloud=%s, device=%s) in %.2fs",
        deg_tile_u,
        len(tgt_active_intvs),
        cloud_backend_name,
        dev,
        timings["total"],
    )

    return S2PipelineResult(
        deg_tile=deg_tile_u,
        frequency=comp_freq.name,
        target_intervals=target_intvs,
        processed_intervals=tgt_active_intvs,
        bands=out_band_names,
        vis=emitted_vis,
        metric_names=metric_names,
        cloud_backend=cloud_backend_name,
        apply_brdf=apply_brdf,
        device=str(dev),
        dst_grid=dst_grid,
        composite_cogs=composite_cogs,
        metric_cogs=metric_cogs,
        stac_catalog=stac_catalog_path,
        timings_sec=timings,
    )


def run_s2_from_yaml(yaml_path: str | Path, **overrides: Any) -> S2PipelineResult:
    """Load flat YAML parameters via ``load_run_yaml`` and invoke ``run_s2_pipeline``."""
    params = load_run_yaml(yaml_path, overrides=overrides)
    return run_s2_pipeline(**params)
