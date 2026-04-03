#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
import argparse
import logging
import sys
from datetime import datetime

from awards.common import yml_logging
from awards.hls.data_access import query_download
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def do(utm_tiles, start_date, end_date, out_dir, product="both", download=True):
    file_util.mkdir(out_dir)
    df, granules = query_download(
        tiles=utm_tiles,
        start_date=start_date,
        end_date=end_date,
        out_dir=out_dir,
        product=product,
        download=download,
    )

    output_csv = f"{out_dir}/download_results.csv"
    df.to_csv(output_csv, index=False)

    logger.info(f"Results saved: {output_csv}")
    logger.info(f"Filtered granules: {len(granules)}")
    logger.info(f"Files: {len(df)}")


def main():
    parser = argparse.ArgumentParser(description="query then download by tiles and date range for HLS data")
    parser.add_argument('-o',
                        '--outdir',
                        help='output dir',
                        required=True)
    parser.add_argument("-p",
                        "--product",
                        required=False,
                        default="both",
                        help="product, 'S30', 'L30', or 'both', default: both")
    parser.add_argument("-start_date",
                        "--start_date",
                        required=True,
                        help="start date, eg: 2021-01-01")
    parser.add_argument("-end_date",
                        "--end_date",
                        required=True,
                        help="end date, eg: 2021-01-01")
    args_util.add_arg_for_tiles(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    outdir = args.outdir
    product = args.product
    start_date = args.start_date
    end_date = args.end_date

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do(tiles_list, start_date, end_date, outdir, product, download=True)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()

        main()

        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
