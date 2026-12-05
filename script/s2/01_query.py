#!/usr/bin/env python
# coding: utf-8

import argparse
import logging
import sys
from datetime import datetime

from awards.common import yml_logging
from awards.s2 import csde
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="query S2 from CDSE, save to data dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-start",
                        "--start_date",
                        required=True,
                        help="start date")
    parser.add_argument("-end",
                        "--end_date",
                        required=True,
                        help="end date")
    parser.add_argument("-o",
                        "--outcsv",
                        required=False,
                        default="./results.csv",
                        help="output csv")
    parser.add_argument("-l",
                        "--level",
                        required=False,
                        default=1,
                        type=int,
                        help="product level, 1 - L1C (default), 2 - L2A")
    parser.add_argument("-cloud",
                        "--cloud_cover",
                        required=False,
                        type=float,
                        help="cloud cover threshold, default 100.0")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    start_date = args.start_date
    end_date = args.end_date
    outcsv = args.outcsv
    level = args.level
    cloud_cover = args.cloud_cover

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    if outcsv is not None:
        file_util.mkdir_for_file(outcsv)
    csde.query(tiles=tiles_list, start_date=start_date, end_date=end_date, 
        product_type=level, max_cloud=cloud_cover, outcsv=outcsv)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        
        main()

        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
