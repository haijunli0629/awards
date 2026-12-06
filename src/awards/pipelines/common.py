from __future__ import annotations

import calendar
import csv
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import torch

if TYPE_CHECKING:
    import pystac

from awards.common import const
from awards.common.intervals import CompositeFrequency, CompositeInterval, CompositeRule
from awards.compute.device import default_cache_dir
from awards.compute.gap_fill import shift_interval
from awards.compute.metrics import SELF_METRIC_NAMES, all_metric_names, compute_metrics_for_bands
from awards.compute.vi import VI_REQUIRED_ROLES, canonical_vi_name, compute_vis, resolve_band_roles
from awards.geo.warp_lut import StaticWarpLUT, build_warp_lut
from awards.io.cog_writer import CogWriteTask, write_cogs_parallel
from awards.io.reader import RasterGrid, grids_spatially_match, inspect_raster
from awards.io.stac_discovery import SceneRecord, normalize_mgrs_tile

logger = logging.getLogger(__name__)


def max_period_for_year(year: int, comp_freq: CompositeFrequency) -> int:
    if comp_freq == CompositeFrequency.CF_1_Day:
        return 366 if calendar.isleap(year) else 365
    return CompositeRule.get_rule(comp_freq).cnt


def parse_interval_spec(spec: str | int, comp_freq: CompositeFrequency, *, is_end: bool) -> CompositeInterval:
    """Parse ``'2022.01'`` or bare year ``'2022'`` into a validated ``CompositeInterval``."""
    if isinstance(spec, bool):
        raise ValueError(f"Invalid interval spec {spec!r}; expected 'YYYY.NN' string or YYYY integer.")
    if isinstance(spec, float):
        raise ValueError(
            f"Interval spec {spec!r} was parsed as a float (e.g. unquoted YAML '2022.10' -> 2022.1). "
            "Quote interval strings in YAML (e.g. '2022.10')."
        )
    s = str(spec).strip()
    if "." in s:
        yr_s, nth_s = s.split(".", 1)
        yr = int(yr_s)
        nth = int(nth_s)
        max_nth = max_period_for_year(yr, comp_freq)
        if not (1 <= nth <= max_nth):
            raise ValueError(f"Period {nth} out of range [1, {max_nth}] for {comp_freq.name} in year {yr}.")
        return CompositeInterval(yr, nth, comp_freq)
    yr = int(s)
    nth = max_period_for_year(yr, comp_freq) if is_end else 1
    return CompositeInterval(yr, nth, comp_freq)


def expand_intervals(start_intv: CompositeInterval, end_intv: CompositeInterval) -> tuple[CompositeInterval, ...]:
    """Enumerate all valid composite intervals from ``start_intv`` through ``end_intv`` inclusive."""
    comp_freq = start_intv.comp_freq
    if end_intv.comp_freq != comp_freq:
        raise ValueError(f"start_freq ({comp_freq.name}) != end_freq ({end_intv.comp_freq.name})")
    if (start_intv.year, start_intv.nth) > (end_intv.year, end_intv.nth):
        raise ValueError(f"start interval ({start_intv.to_string()}) > end interval ({end_intv.to_string()})")

    out: list[CompositeInterval] = []
    for year in range(start_intv.year, end_intv.year + 1):
        first_nth = start_intv.nth if year == start_intv.year else 1
        last_nth = end_intv.nth if year == end_intv.year else max_period_for_year(year, comp_freq)
        for nth in range(first_nth, last_nth + 1):
            out.append(CompositeInterval(year, nth, comp_freq))
    return tuple(out)


def build_interval_window(
    start: str | int,
    end: str | int,
    comp_freq: CompositeFrequency,
) -> tuple[CompositeInterval, CompositeInterval, tuple[CompositeInterval, ...], tuple[CompositeInterval, ...]]:
    """Build target intervals plus leading/trailing cross-year gap-fill buffer intervals."""
    rule = CompositeRule.get_rule(comp_freq)
    start_intv = parse_interval_spec(start, comp_freq, is_end=False)
    end_intv = parse_interval_spec(end, comp_freq, is_end=True)
    target_intvs = expand_intervals(start_intv, end_intv)

    radius = rule.gap_fill_interval
    buf_prev = tuple(shift_interval(start_intv, -k) for k in range(radius, 0, -1))
    buf_nxt = tuple(shift_interval(end_intv, k) for k in range(1, radius + 1))
    all_intvs = buf_prev + target_intvs + buf_nxt
    return start_intv, end_intv, target_intvs, all_intvs


def read_utm_tiles_from_csv(csv_path: str | Path, deg_tile: str) -> list[str]:
    """Read UTM tiles mapped to ``deg_tile`` from an AWARDS tile-join CSV."""
    target = deg_tile.strip().upper()
    tiles: list[str] = []
    seen: set[str] = set()
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Tile join CSV {csv_path} is empty or missing a header row.")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c is not None}
        deg_col = cols.get("deg_tile") or cols.get("degree_tile")
        utm_col = cols.get("utm_tile") or cols.get("mgrs_tile")
        if deg_col is None or utm_col is None:
            raise ValueError(
                f"Tile join CSV {csv_path} must contain 'deg_tile'/'degree_tile' and 'utm_tile'/'mgrs_tile' "
                f"columns, found {reader.fieldnames}."
            )
        for row in reader:
            dval = (row.get(deg_col) or "").strip().upper()
            uval = (row.get(utm_col) or "").strip()
            if dval == target and uval:
                norm = normalize_mgrs_tile(uval)
                if norm not in seen:
                    seen.add(norm)
                    tiles.append(norm)
    return tiles


def resolve_utm_tile_filter(
    deg_tile_u: str,
    utm_tiles: Sequence[str] | None,
    tile_join_csv: str | Path | None,
) -> list[str] | None:
    if utm_tiles is not None:
        return list(dict.fromkeys(normalize_mgrs_tile(t) for t in utm_tiles))
    if tile_join_csv is not None:
        resolved = read_utm_tiles_from_csv(tile_join_csv, deg_tile_u)
        if not resolved:
            raise ValueError(f"No UTM tiles mapped to {deg_tile_u!r} in {tile_join_csv}")
        return resolved
    return None


def scene_interval_for_record(rec: SceneRecord, comp_freq: CompositeFrequency) -> CompositeInterval:
    """Assign a ``SceneRecord`` to its AWARDS ``CompositeInterval``."""
    rule = CompositeRule.get_rule(comp_freq)
    if comp_freq == CompositeFrequency.CF_1_Month:
        return CompositeInterval(rec.year, rec.sensing_time.month, comp_freq)
    if comp_freq == CompositeFrequency.CF_1_Day:
        return CompositeInterval(rec.year, rec.doy, comp_freq)
    nth = min(((rec.doy - 1) // rule.interval) + 1, rule.cnt)
    return CompositeInterval(rec.year, nth, comp_freq)


def resolve_vi_plan(
    vi_list: Sequence[str],
    vi_rank_band: str | None,
    *,
    write_metrics: bool,
) -> tuple[tuple[str, ...], str | None, tuple[str, ...]]:
    vi_tuple = tuple(dict.fromkeys(canonical_vi_name(v) for v in vi_list)) if vi_list else ()
    vi_rank_canon = canonical_vi_name(vi_rank_band) if vi_rank_band else None
    if vi_rank_canon is not None and vi_rank_canon not in vi_tuple and write_metrics:
        vi_compute_tuple = vi_tuple + (vi_rank_canon,)
    else:
        vi_compute_tuple = vi_tuple
    return vi_tuple, vi_rank_canon, vi_compute_tuple


def build_tile_warp_luts(
    ordered_tiles: Sequence[str],
    tile_ref_assets: Mapping[str, str],
    *,
    deg_tile: str,
    ref_shp: str | Path | None,
    bounds: Sequence[float] | None,
    resolution: float,
    cache_dir: str | Path | None,
    device: torch.device,
) -> tuple[dict[str, StaticWarpLUT], dict[str, RasterGrid], RasterGrid]:
    """Build or load cached ``StaticWarpLUT`` objects on ``device`` for every present UTM tile."""
    if not ordered_tiles:
        raise ValueError(f"No UTM tiles with matching scenes are available to build warp LUTs for {deg_tile}.")

    lut_cache = Path(cache_dir).expanduser() if cache_dir is not None else (default_cache_dir() / "warp_luts")
    luts_dev: dict[str, StaticWarpLUT] = {}
    tile_src_grids: dict[str, RasterGrid] = {}
    dst_grid: RasterGrid | None = None

    for tile in ordered_tiles:
        src_grid = inspect_raster(tile_ref_assets[tile])
        tile_src_grids[tile] = src_grid
        if ref_shp is not None:
            lut_obj = build_warp_lut(
                src_grid,
                ref_shp=ref_shp,
                cutline_shp=ref_shp,
                resolution=resolution,
                cache_dir=lut_cache,
            )
        elif bounds is not None:
            lut_obj = build_warp_lut(
                src_grid,
                bounds=bounds,
                resolution=resolution,
                cache_dir=lut_cache,
            )
        else:
            lut_obj = build_warp_lut(
                src_grid,
                deg_tile=deg_tile,
                resolution=resolution,
                cache_dir=lut_cache,
            )
        luts_dev[tile] = lut_obj.to(device)
        if dst_grid is None:
            dst_grid = lut_obj.dst_grid
        elif not grids_spatially_match(dst_grid, lut_obj.dst_grid):
            raise ValueError(
                f"UTM tile {tile} LUT destination grid {lut_obj.dst_grid.shape} does not match {dst_grid.shape}"
            )

    if dst_grid is None:
        raise ValueError(f"Failed to resolve destination grid for {deg_tile}.")
    return luts_dev, tile_src_grids, dst_grid


def resolve_runnable_vis(
    band_names: Sequence[str],
    vi_names: Sequence[str],
    *,
    use_nnir: bool,
    warn: bool = False,
) -> tuple[str, ...]:
    """Return canonical VIs whose required spectral band roles are present in ``band_names``."""
    if not vi_names:
        return ()
    canon_list = list(dict.fromkeys(canonical_vi_name(v) for v in vi_names))
    roles = resolve_band_roles({b: True for b in band_names}, use_nnir=use_nnir)
    runnable: list[str] = []
    for vname in canon_list:
        missing = [r for r in VI_REQUIRED_ROLES[vname] if r not in roles]
        if missing:
            if warn:
                logger.warning("Skipping VI %s: missing required band role(s) %s", vname, missing)
        else:
            runnable.append(vname)
    return tuple(runnable)


def compute_vi_cubes(
    filled_vals: Mapping[str, torch.Tensor],
    band_names: Sequence[str],
    vi_names: Sequence[str],
    *,
    t_tgt: int,
    h_deg: int,
    w_deg: int,
    nodata: int | Sequence[int],
    use_nnir: bool,
    tile_chunk_rows: int,
    device: torch.device,
    compile_mode: str | None,
) -> dict[str, torch.Tensor]:
    """Compute requested Vegetation Indices row-chunked on ``device`` into CPU ``(T, H, W)`` cubes."""
    vi_cubes: dict[str, torch.Tensor] = {}
    if not vi_names or t_tgt == 0:
        return vi_cubes

    runnable_vis = resolve_runnable_vis(band_names, vi_names, use_nnir=use_nnir, warn=True)
    if not runnable_vis:
        return vi_cubes

    chunk = h_deg if (tile_chunk_rows <= 0 or tile_chunk_rows >= h_deg) else int(tile_chunk_rows)
    for t_i in range(t_tgt):
        for y0 in range(0, h_deg, chunk):
            y1 = min(y0 + chunk, h_deg)
            strip_bands = {b: filled_vals[b][t_i, y0:y1, :] for b in band_names}
            vi_strip = compute_vis(
                strip_bands,
                runnable_vis,
                nodata=nodata,
                out_nodata=const.Int16_NoData,
                use_nnir=use_nnir,
                skip_missing_bands=False,
                device=device,
                compile_mode=compile_mode,
            )
            if not vi_cubes:
                for vname in vi_strip:
                    vi_cubes[vname] = torch.empty((t_tgt, h_deg, w_deg), dtype=torch.int16)
            for vname, vten in vi_strip.items():
                vi_cubes[vname][t_i, y0:y1, :] = vten.to("cpu")
    return vi_cubes


def format_interval_period(intv: CompositeInterval) -> str:
    if intv.comp_freq == CompositeFrequency.CF_1_Day:
        return f"{intv.nth:03d}"
    return f"{intv.nth:02d}"


def write_composite_cogs_and_stac(
    *,
    out_root: Path,
    deg_tile_u: str,
    comp_freq: CompositeFrequency,
    tgt_active_intvs: Sequence[CompositeInterval],
    band_names: Sequence[str],
    emitted_vis: Sequence[str],
    filled_vals: Mapping[str, torch.Tensor],
    vi_cubes: Mapping[str, torch.Tensor],
    filled_doys: Mapping[str, torch.Tensor],
    filled_qas: Mapping[str, torch.Tensor] | None,
    deg_all_obs: Mapping[CompositeInterval, torch.Tensor],
    deg_valid_obs: Mapping[CompositeInterval, torch.Tensor],
    sr_nodata: int,
    file_prefix: str,
    item_prefix: str,
    sensor_label: str,
    extra_stac_properties: Mapping[str, Any] | None,
    cog_kwargs: Mapping[str, Any],
    write_obs_counts: bool,
    write_stac: bool,
    max_workers: int,
) -> tuple[dict[str, dict[str, Path]], list[pystac.Item]]:
    """Write per-interval composite ZSTD COGs and build corresponding STAC items."""
    composite_cogs: dict[str, dict[str, Path]] = {}
    stac_items: list[pystac.Item] = []
    comp_tasks: list[CogWriteTask] = []
    comp_stac_meta: list[tuple[CompositeInterval, str, dict[str, Path]]] = []

    doy_band_names = tuple(f"MetaDoy-{b}" for b in band_names)
    qa_band_names = tuple(f"MetaQa-{b}" for b in band_names) if filled_qas is not None else ()

    for t_i, intv in enumerate(tgt_active_intvs):
        intv_str = intv.to_string()
        period_str = format_interval_period(intv)
        comp_dir = out_root / "composites" / deg_tile_u / comp_freq.name / str(intv.year)
        prefix = f"{file_prefix}.{deg_tile_u}.{comp_freq.name}.{intv.year}.{period_str}"
        assets_for_intv: dict[str, Path] = {}

        sr_path = comp_dir / f"{prefix}.sr.tif"
        comp_tasks.append(
            CogWriteTask(
                path=sr_path,
                data_fn=lambda idx=t_i: torch.stack([filled_vals[b][idx] for b in band_names], dim=0),
                kwargs=dict(nodata=sr_nodata, band_names=band_names, discrete=False, **cog_kwargs),
            )
        )
        assets_for_intv["sr"] = sr_path

        if emitted_vis:
            vi_path = comp_dir / f"{prefix}.vi.tif"
            comp_tasks.append(
                CogWriteTask(
                    path=vi_path,
                    data_fn=lambda idx=t_i: torch.stack([vi_cubes[v][idx] for v in emitted_vis], dim=0),
                    kwargs=dict(nodata=const.Int16_NoData, band_names=emitted_vis, discrete=False, **cog_kwargs),
                )
            )
            assets_for_intv["vi"] = vi_path

        doy_path = comp_dir / f"{prefix}.meta_doy.tif"
        comp_tasks.append(
            CogWriteTask(
                path=doy_path,
                data_fn=lambda idx=t_i: torch.stack([filled_doys[b][idx] for b in band_names], dim=0),
                kwargs=dict(nodata=const.Int16_NoData, band_names=doy_band_names, discrete=True, **cog_kwargs),
            )
        )
        assets_for_intv["meta_doy"] = doy_path

        if filled_qas is not None:
            qa_path = comp_dir / f"{prefix}.meta_qa.tif"
            comp_tasks.append(
                CogWriteTask(
                    path=qa_path,
                    data_fn=lambda idx=t_i: torch.stack([filled_qas[b][idx] for b in band_names], dim=0),
                    kwargs=dict(nodata=const.UInt8_NoData, band_names=qa_band_names, discrete=True, **cog_kwargs),
                )
            )
            assets_for_intv["meta_qa"] = qa_path

        if write_obs_counts and intv in deg_all_obs:
            obs_path = comp_dir / f"{prefix}.obs.tif"
            comp_tasks.append(
                CogWriteTask(
                    path=obs_path,
                    data_fn=lambda iv=intv: torch.stack([deg_all_obs[iv], deg_valid_obs[iv]], dim=0),
                    kwargs=dict(nodata=const.UInt8_NoData, band_names=("AllObs", "ValidObs"), discrete=True, **cog_kwargs),
                )
            )
            assets_for_intv["obs"] = obs_path

        composite_cogs[intv_str] = assets_for_intv
        comp_stac_meta.append((intv, period_str, assets_for_intv))

    write_cogs_parallel(comp_tasks, max_workers=max_workers)

    if write_stac:
        from awards.io.stac_export import awards_interval, build_stac_item

        extra_props = dict(extra_stac_properties or {})
        for intv, period_str, assets_for_intv in comp_stac_meta:
            item_id = f"{item_prefix}-{deg_tile_u}-{comp_freq.name}-{intv.year}-{period_str}"
            start_dt, end_dt = awards_interval(intv.year, comp_freq.name, intv.nth)
            stac_items.append(
                build_stac_item(
                    item_id,
                    assets_for_intv,
                    start_datetime=start_dt,
                    end_datetime=end_dt,
                    properties={
                        "awards:sensor": sensor_label,
                        "awards:tile": deg_tile_u,
                        "awards:composite": comp_freq.name,
                        "awards:period": intv.nth,
                        **extra_props,
                        "awards:product": "composite",
                    },
                )
            )

    return composite_cogs, stac_items


def resolve_metric_band_targets(
    metrics_bands: Sequence[str] | None,
    band_names: Sequence[str],
    emitted_vis: Sequence[str],
    all_cubes: Mapping[str, torch.Tensor],
    *,
    allow_nbar_prefix: bool = False,
) -> list[str]:
    if metrics_bands is None:
        return list(band_names) + list(emitted_vis)

    lower_lookup = {k.lower(): k for k in all_cubes}
    resolved: list[str] = []
    seen: set[str] = set()
    for mb in metrics_bands:
        key = str(mb).strip()
        cand: str | None = None
        if key in all_cubes:
            cand = key
        elif allow_nbar_prefix and f"{const.NBAR_PREFIX}{key}" in all_cubes:
            cand = f"{const.NBAR_PREFIX}{key}"
        elif key.lower() in lower_lookup:
            cand = lower_lookup[key.lower()]
        elif allow_nbar_prefix and f"{const.NBAR_PREFIX}{key}".lower() in lower_lookup:
            cand = lower_lookup[f"{const.NBAR_PREFIX}{key}".lower()]
        else:
            try:
                vi_c = canonical_vi_name(key)
            except ValueError:
                vi_c = None
            if vi_c is not None and vi_c in all_cubes:
                cand = vi_c
        if cand is None:
            raise KeyError(f"metrics_bands entry {mb!r} not available in pipeline outputs: {sorted(all_cubes)}")
        if cand not in seen:
            seen.add(cand)
            resolved.append(cand)
    return resolved


def compute_and_write_metric_cogs(
    *,
    out_root: Path,
    deg_tile_u: str,
    comp_freq: CompositeFrequency,
    start_intv: CompositeInterval,
    end_intv: CompositeInterval,
    band_names: Sequence[str],
    emitted_vis: Sequence[str],
    metrics_bands: Sequence[str] | None,
    filled_vals: Mapping[str, torch.Tensor],
    vi_cubes: Mapping[str, torch.Tensor],
    vi_rank_canon: str | None,
    sr_invalid: Sequence[int],
    allow_nbar_prefix: bool,
    file_prefix: str,
    item_prefix: str,
    sensor_label: str,
    cog_kwargs: Mapping[str, Any],
    tile_chunk_rows: int,
    device: torch.device,
    compile_mode: str | None,
    write_stac: bool,
    max_workers: int,
    overwrite: bool,
) -> tuple[dict[str, Path], tuple[str, ...], pystac.Item | None, float, float]:
    """Stream 54-metric computation and ZSTD COG writes in memory-bounded batches."""
    all_cubes: dict[str, torch.Tensor] = {**filled_vals, **vi_cubes}
    target_metric_bands = resolve_metric_band_targets(
        metrics_bands,
        band_names,
        emitted_vis,
        all_cubes,
        allow_nbar_prefix=allow_nbar_prefix,
    )

    vi_stack_rank = vi_cubes.get(vi_rank_canon) if vi_rank_canon is not None else None
    if vi_rank_canon is not None and vi_stack_rank is None:
        logger.warning(
            "Ranking VI %s could not be computed (missing required bands); emitting 27 self-ranked metrics only.",
            vi_rank_canon,
        )

    effective_vi_rank = vi_rank_canon if vi_stack_rank is not None else None
    metric_names: tuple[str, ...] = (
        all_metric_names(effective_vi_rank) if effective_vi_rank is not None else SELF_METRIC_NAMES
    )

    range_tag = f"{start_intv.to_string()}-{end_intv.to_string()}"
    met_dir = out_root / "metrics" / range_tag / deg_tile_u / comp_freq.name
    metric_cogs: dict[str, Path] = {}
    met_assets: dict[str, Path] = {}

    if not target_metric_bands:
        return metric_cogs, (), None, 0.0, 0.0

    sample_cube = all_cubes[target_metric_bands[0]]
    _, h_deg, w_deg = sample_cube.shape
    bytes_per_band = len(metric_names) * h_deg * w_deg * 2
    batch_size = max(1, min(max_workers, int(4_000_000_000 // max(bytes_per_band, 1))))

    groups: list[tuple[list[str], Sequence[int]]] = [
        ([b for b in target_metric_bands if b in filled_vals], sr_invalid),
        ([b for b in target_metric_bands if b in vi_cubes and b not in filled_vals], (const.Int16_NoData,)),
    ]

    t_compute = 0.0
    t_write = 0.0

    for group_bands, band_invalid in groups:
        for b0 in range(0, len(group_bands), batch_size):
            batch = group_bands[b0 : b0 + batch_size]
            pending: dict[str, torch.Tensor] = {}
            batch_paths: dict[str, Path] = {}
            for bname in batch:
                m_path = met_dir / f"{file_prefix}.{deg_tile_u}.{comp_freq.name}.{range_tag}.{bname}.metrics.tif"
                metric_cogs[bname] = m_path
                met_assets[f"metrics_{bname}"] = m_path
                batch_paths[bname] = m_path
                if overwrite or not (m_path.is_file() and m_path.stat().st_size > 0):
                    pending[bname] = all_cubes[bname]

            if not pending:
                continue

            t0 = time.perf_counter()
            batch_metrics, metric_names = compute_metrics_for_bands(
                pending,
                vi_stack=vi_stack_rank,
                band_invalid=band_invalid,
                vi_invalid=(const.Int16_NoData,),
                vi_name=effective_vi_rank or "NDVI",
                out_nodata=const.Int16_NoData,
                tile_chunk_rows=tile_chunk_rows,
                device=device,
                compile_mode=compile_mode,
                return_cpu=True,
            )
            t_compute += time.perf_counter() - t0

            t0 = time.perf_counter()
            tasks = [
                CogWriteTask(
                    path=batch_paths[bname],
                    data=batch_metrics[bname],
                    kwargs=dict(nodata=const.Int16_NoData, band_names=metric_names, discrete=False, **cog_kwargs),
                )
                for bname in pending
            ]
            write_cogs_parallel(tasks, max_workers=max_workers)
            t_write += time.perf_counter() - t0
            batch_metrics.clear()

    stac_item: pystac.Item | None = None
    if write_stac and met_assets:
        from awards.io.stac_export import awards_range_interval, build_stac_item

        t0 = time.perf_counter()
        item_id = f"{item_prefix}-{deg_tile_u}-{comp_freq.name}-{range_tag.replace('.', '_')}-metrics"
        start_dt, end_dt = awards_range_interval(start_intv.to_string(), end_intv.to_string(), comp_freq.name)
        stac_item = build_stac_item(
            item_id,
            met_assets,
            start_datetime=start_dt,
            end_datetime=end_dt,
            properties={
                "awards:sensor": sensor_label,
                "awards:tile": deg_tile_u,
                "awards:composite": comp_freq.name,
                "awards:range": range_tag,
                "awards:vi_rank": effective_vi_rank,
                "awards:product": "metrics",
            },
        )
        t_write += time.perf_counter() - t0

    return metric_cogs, metric_names, stac_item, t_compute, t_write


def check_existing_pipeline_outputs(
    *,
    out_root: Path,
    deg_tile_u: str,
    comp_freq: CompositeFrequency,
    start_intv: CompositeInterval,
    end_intv: CompositeInterval,
    tgt_active_intvs: Sequence[CompositeInterval],
    band_names: Sequence[str],
    vi_tuple: Sequence[str],
    vi_compute_tuple: Sequence[str],
    vi_rank_canon: str | None,
    metrics_bands: Sequence[str] | None,
    use_nnir: bool,
    allow_nbar_prefix: bool,
    file_prefix: str,
    item_prefix: str,
    sensor_label: str,
    extra_stac_properties: Mapping[str, Any] | None,
    has_qa: bool,
    write_composites: bool,
    write_metrics: bool,
    write_obs_counts: bool,
    write_stac: bool,
    catalog_id: str,
    collection_id: str,
    stac_title: str,
    stac_description: str,
) -> tuple[RasterGrid, tuple[str, ...], tuple[str, ...], dict[str, dict[str, Path]], dict[str, Path], Path | None] | None:
    """Return existing non-empty outputs when ``overwrite=False`` and 100% of requested COGs exist."""
    if not write_composites and not write_metrics:
        return None

    runnable_compute = set(resolve_runnable_vis(band_names, vi_compute_tuple, use_nnir=use_nnir, warn=False))
    emitted_vis = tuple(v for v in vi_tuple if v in runnable_compute)

    composite_cogs: dict[str, dict[str, Path]] = {}
    comp_meta: list[tuple[CompositeInterval, str, dict[str, Path]]] = []
    first_cog: Path | None = None

    if write_composites:
        for intv in tgt_active_intvs:
            intv_str = intv.to_string()
            period_str = format_interval_period(intv)
            comp_dir = out_root / "composites" / deg_tile_u / comp_freq.name / str(intv.year)
            prefix = f"{file_prefix}.{deg_tile_u}.{comp_freq.name}.{intv.year}.{period_str}"
            assets_for_intv: dict[str, Path] = {"sr": comp_dir / f"{prefix}.sr.tif"}
            if emitted_vis:
                assets_for_intv["vi"] = comp_dir / f"{prefix}.vi.tif"
            assets_for_intv["meta_doy"] = comp_dir / f"{prefix}.meta_doy.tif"
            if has_qa:
                assets_for_intv["meta_qa"] = comp_dir / f"{prefix}.meta_qa.tif"
            if write_obs_counts:
                assets_for_intv["obs"] = comp_dir / f"{prefix}.obs.tif"
            for p in assets_for_intv.values():
                if not (p.is_file() and p.stat().st_size > 0):
                    return None
                if first_cog is None:
                    first_cog = p
            composite_cogs[intv_str] = assets_for_intv
            comp_meta.append((intv, period_str, assets_for_intv))

    metric_cogs: dict[str, Path] = {}
    met_assets: dict[str, Path] = {}
    metric_names: tuple[str, ...] = ()
    effective_vi_rank: str | None = None
    range_tag = f"{start_intv.to_string()}-{end_intv.to_string()}"

    if write_metrics:
        all_keys: dict[str, Any] = {b: None for b in (*band_names, *runnable_compute)}
        target_metric_bands = resolve_metric_band_targets(
            metrics_bands,
            band_names,
            emitted_vis,
            all_keys,
            allow_nbar_prefix=allow_nbar_prefix,
        )
        effective_vi_rank = vi_rank_canon if (vi_rank_canon is not None and vi_rank_canon in runnable_compute) else None
        if target_metric_bands:
            metric_names = all_metric_names(effective_vi_rank) if effective_vi_rank is not None else SELF_METRIC_NAMES
            met_dir = out_root / "metrics" / range_tag / deg_tile_u / comp_freq.name
            for bname in target_metric_bands:
                m_path = met_dir / f"{file_prefix}.{deg_tile_u}.{comp_freq.name}.{range_tag}.{bname}.metrics.tif"
                if not (m_path.is_file() and m_path.stat().st_size > 0):
                    return None
                if first_cog is None:
                    first_cog = m_path
                metric_cogs[bname] = m_path
                met_assets[f"metrics_{bname}"] = m_path

    if first_cog is None:
        return None

    dst_grid = inspect_raster(first_cog)
    stac_catalog_path: Path | None = None
    if write_stac:
        stac_cat_file = out_root / "stac" / "catalog.json"
        if stac_cat_file.is_file() and stac_cat_file.stat().st_size > 0:
            stac_catalog_path = stac_cat_file
        else:
            from awards.io.stac_export import awards_interval, awards_range_interval, build_stac_item

            stac_items: list[pystac.Item] = []
            extra_props = dict(extra_stac_properties or {})
            for intv, period_str, assets_for_intv in comp_meta:
                item_id = f"{item_prefix}-{deg_tile_u}-{comp_freq.name}-{intv.year}-{period_str}"
                start_dt, end_dt = awards_interval(intv.year, comp_freq.name, intv.nth)
                stac_items.append(
                    build_stac_item(
                        item_id,
                        assets_for_intv,
                        start_datetime=start_dt,
                        end_datetime=end_dt,
                        properties={
                            "awards:sensor": sensor_label,
                            "awards:tile": deg_tile_u,
                            "awards:composite": comp_freq.name,
                            "awards:period": intv.nth,
                            **extra_props,
                            "awards:product": "composite",
                        },
                    )
                )
            if met_assets:
                item_id = f"{item_prefix}-{deg_tile_u}-{comp_freq.name}-{range_tag.replace('.', '_')}-metrics"
                start_dt, end_dt = awards_range_interval(start_intv.to_string(), end_intv.to_string(), comp_freq.name)
                stac_items.append(
                    build_stac_item(
                        item_id,
                        met_assets,
                        start_datetime=start_dt,
                        end_datetime=end_dt,
                        properties={
                            "awards:sensor": sensor_label,
                            "awards:tile": deg_tile_u,
                            "awards:composite": comp_freq.name,
                            "awards:range": range_tag,
                            "awards:vi_rank": effective_vi_rank,
                            "awards:product": "metrics",
                        },
                    )
                )
            stac_catalog_path = finalize_stac_catalog(
                out_root / "stac",
                stac_items,
                catalog_id=catalog_id,
                collection_id=collection_id,
                title=stac_title,
                description=stac_description,
            )

    return dst_grid, emitted_vis, metric_names, composite_cogs, metric_cogs, stac_catalog_path


def finalize_stac_catalog(
    stac_root: Path,
    stac_items: Sequence[pystac.Item],
    *,
    catalog_id: str,
    collection_id: str,
    title: str,
    description: str,
) -> Path | None:
    if not stac_items:
        return None
    from awards.io.stac_export import write_stac_catalog

    return write_stac_catalog(
        stac_root,
        stac_items,
        catalog_id=catalog_id,
        collection_id=collection_id,
        title=title,
        description=description,
        merge_existing=True,
    )
