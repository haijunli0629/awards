#!/usr/bin/env python
# coding: utf-8

import argparse
import logging
import sys
from datetime import datetime

from awards.common import yml_logging
from awards.s2 import csde
from awards.util import args_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="download S2 from CDSE, save to data dir")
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
                        "--outdir",
                        required=True,
                        help="output directory")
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
    parser.add_argument("--overwrite",
                        dest="overwrite",
                        action='store_true',
                        help="whether to overwrite the existing files")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    start_date = args.start_date
    end_date = args.end_date
    outdir = args.outdir
    level = args.level
    cloud_cover = args.cloud_cover
    overwrite = args.overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    csde.download(start_date, end_date, tiles_list, cloud_cover, level, outdir, overwrite)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        
        main()

        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
