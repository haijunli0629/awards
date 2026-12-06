#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from awards.common import yml_logging
from awards.hls.data_access import query_download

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


def do(utm_tiles, start_date, end_date, out_dir, product="both", download=False):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df, granules = query_download(
        tiles=utm_tiles,
        start_date=start_date,
        end_date=end_date,
        out_dir=out_dir,
        product=product,
        download=download,
    )

    output_csv = str(Path(out_dir) / "query_results.csv")
    df.to_csv(output_csv, index=False)

    logger.info("Results saved: %s", output_csv)
    logger.info("Filtered granules: %d", len(granules))
    logger.info("Files: %d", len(df))


def main():
    parser = argparse.ArgumentParser(description="Query NASA Earthdata HLS granules by MGRS tile and date range.")
    parser.add_argument("-o", "--outdir", help="Output directory", required=True)
    parser.add_argument(
        "-p",
        "--product",
        required=False,
        default="both",
        help="Product: 'S30', 'L30', or 'both' (default: both)",
    )
    parser.add_argument("-start_date", "--start_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("-end_date", "--end_date", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("-t", "--tiles_list", nargs="*", required=False, help="MGRS tile IDs")
    parser.add_argument("-cft", "--tiles_conf", nargs="?", required=False, help="Text file with one tile per line")

    args = parser.parse_args()
    logger.info("Usage: %s", " ".join(sys.argv))
    tiles = resolve_tiles_list(args.tiles_list, args.tiles_conf)
    do(tiles, args.start_date, args.end_date, args.outdir, product=args.product, download=False)


if __name__ == "__main__":
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()
        logger.info("done, running_time: %s", datetime.now() - begin_time)
    except Exception as exc:
        logger.exception(exc)
        sys.exit(-1)
