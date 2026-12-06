#!/usr/bin/env python

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from typing import Any

from awards.compute.device import load_run_yaml
from awards.pipelines.s2 import run_s2_pipeline

logger = logging.getLogger(__name__)


def setup_cli_logging() -> None:
    try:
        from awards.common import yml_logging

        yml_logging.setup_logging()
    except ImportError:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fused PyTorch Sentinel-2 ARD pipeline (N0400 + CloudMask + RTLSR BRDF + Composite + Degree-Tile + Gap-Fill + VIs + 54 Metrics -> ZSTD COGs + STAC)"
    )
    parser.add_argument("--config", help="Optional flat YAML file with pipeline parameters")
    parser.add_argument("-t", "--deg_tile", help="Degree tile name (e.g. N40W100)")
    parser.add_argument("--start", help="Start interval (e.g. 2022.13 or 2022)")
    parser.add_argument("--end", help="End interval (e.g. 2022.17 or 2022)")
    parser.add_argument("-i", "--indir", help="Root directory containing raw Sentinel-2 L2A .SAFE directories")
    parser.add_argument("-o", "--outdir", help="Output directory for ZSTD COGs and STAC catalog")
    parser.add_argument("-f", "--frequency", help="Composite frequency: 10d (default), 1w, 15d, 2w, 1m, 3m, 1y")
    parser.add_argument("-r", "--resolution", type=float, help="Output WGS84 resolution in degrees (default: 0.0001)")
    parser.add_argument("--utm_tiles", nargs="+", help="Explicit UTM tiles to include (e.g. 14TNL)")
    parser.add_argument("--tile_join_csv", help="Optional CSV mapping utm_tile -> deg_tile")
    parser.add_argument("--ref_shp", help="Optional degree-tile shapefile for exact extent + cutline")
    parser.add_argument("-b", "--bands", nargs="+", help="Sentinel-2 bands to process (e.g. B02 B03 B04 B08 B11 B12)")
    parser.add_argument("--vi_list", nargs="+", help="Vegetation indices to compute")
    parser.add_argument("--vi_rank_band", help="VI used to rank the 27 VI-ranked metrics (default: NDVI)")
    parser.add_argument("--metrics_bands", nargs="+", help="Subset of bands/VIs for 54-metric COGs")
    parser.add_argument(
        "--cloud_backend",
        help="Cloud masker backend: fmask_scl_union (default), scl_only, scl_add_union, fmask_only",
    )
    parser.add_argument(
        "--apply_brdf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply RTLSR BRDF NBAR correction (default: True)",
    )
    parser.add_argument("--harmonize_n0400", help="Baseline >= 04.00 DN offset mode: auto (default), true, false")
    parser.add_argument(
        "--preserve_signed_sr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Preserve negative post-N0400 surface reflectance down to -1000 (default: True)",
    )
    parser.add_argument("--resample_mode", help="20m->10m resampling mode: nearest (default), bilinear, bicubic")
    parser.add_argument("--device", help="PyTorch device: auto, cpu, cuda, cuda:0, mps (default: auto)")
    parser.add_argument("--compile_mode", help="Optional torch.compile mode: default, reduce-overhead")
    parser.add_argument("--compress", help="COG compression codec: ZSTD (default), LZW, DEFLATE")
    parser.add_argument("--blocksize", type=int, help="COG internal tile blocksize (default: 512)")
    parser.add_argument("--tile_chunk_rows", type=int, help="Row chunk size for BRDF/gap-fill/VI/metrics (default: 1024)")
    parser.add_argument("--max_workers", type=int, help="Parallel I/O worker threads (default: 8)")
    parser.add_argument("--cache_dir", help="Directory for cached StaticWarpLUTs")
    parser.add_argument(
        "--write_composites",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write per-interval composite COGs (default: True)",
    )
    parser.add_argument(
        "--write_metrics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute and write 54-band metric COGs (default: True)",
    )
    parser.add_argument(
        "--write_obs_counts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write AllObs/ValidObs COGs (default: True)",
    )
    parser.add_argument(
        "--write_stac",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write STAC 1.0 catalog (default: True)",
    )
    parser.add_argument(
        "--validate_cog",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Validate every written COG with rio-cogeo (default: False)",
    )
    parser.add_argument(
        "--fill_empty_intervals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Interpolate empty calendar intervals with zero scenes (default: False)",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overwrite existing output COGs (default: True)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_cli_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    params: dict[str, Any] = load_run_yaml(args.config) if args.config else {}

    param_keys = (
        "deg_tile",
        "start",
        "end",
        "indir",
        "outdir",
        "frequency",
        "resolution",
        "utm_tiles",
        "tile_join_csv",
        "ref_shp",
        "bands",
        "vi_list",
        "vi_rank_band",
        "metrics_bands",
        "cloud_backend",
        "apply_brdf",
        "harmonize_n0400",
        "preserve_signed_sr",
        "resample_mode",
        "device",
        "compile_mode",
        "compress",
        "blocksize",
        "tile_chunk_rows",
        "max_workers",
        "cache_dir",
        "write_composites",
        "write_metrics",
        "write_obs_counts",
        "write_stac",
        "validate_cog",
        "fill_empty_intervals",
        "overwrite",
    )
    for key in param_keys:
        val = getattr(args, key)
        if val is not None:
            params[key] = val

    missing = [k for k in ("deg_tile", "start", "end", "indir") if params.get(k) is None]
    if missing:
        parser.error(f"Missing required parameters (via CLI or --config YAML): {missing}")

    begin_time = datetime.now()
    result = run_s2_pipeline(**params)
    logger.info(
        "Done: deg_tile=%s intervals=%d cloud=%s device=%s stac=%s elapsed=%s",
        result.deg_tile,
        len(result.processed_intervals),
        result.cloud_backend,
        result.device,
        result.stac_catalog,
        datetime.now() - begin_time,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logger.exception(exc)
        sys.exit(1)
