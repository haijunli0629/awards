#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from awards.common import yml_logging
from awards.s2 import csde

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def resolve_tiles_list(tiles_list: list[str] | None, tiles_conf: str | None) -> list[str]:
    has_list = bool(tiles_list)
    has_conf = tiles_conf is not None
    if has_list and has_conf:
        raise ValueError("Provide either --tiles_list or --tiles_conf, not both.")
    if has_conf:
        return [
            line.strip()
            for line in Path(tiles_conf).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    if not has_list:
        raise ValueError("One of --tiles_list or --tiles_conf is required.")
    return list(tiles_list)


def main():
    parser = argparse.ArgumentParser(description="Download Sentinel-2 products from Copernicus CDSE.")
    parser.add_argument("-t", "--tiles_list", nargs="*", required=False, help="MGRS tile IDs")
    parser.add_argument("-cft", "--tiles_conf", nargs="?", required=False, help="Text file with one tile per line")
    parser.add_argument("-start", "--start_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("-end", "--end_date", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("-o", "--outdir", required=True, help="Output directory")
    parser.add_argument(
        "-l",
        "--level",
        required=False,
        default=1,
        type=int,
        help="Product level: 1 - L1C (default), 2 - L2A",
    )
    parser.add_argument(
        "-cloud",
        "--cloud_cover",
        required=False,
        type=float,
        help="Maximum cloud cover percentage (0-100)",
    )
    parser.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        help="Overwrite existing downloaded files",
    )

    args = parser.parse_args()
    logger.info("Usage: %s", " ".join(sys.argv))
    tiles = resolve_tiles_list(args.tiles_list, args.tiles_conf)
    csde.download(
        args.start_date,
        args.end_date,
        tiles,
        args.cloud_cover,
        args.level,
        args.outdir,
        args.overwrite,
    )


if __name__ == "__main__":
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()
        logger.info("done, running_time: %s", datetime.now() - begin_time)
    except Exception as exc:
        logger.exception(exc)
        sys.exit(-1)
