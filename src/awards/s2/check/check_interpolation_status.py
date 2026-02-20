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

import numpy as np

from awards.common import const
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(indir, tiles, sub_directory, start_month, end_month):
    tile_set = set()
    for tile in tiles:
        tile_dir = "%s/%s/%s" % (indir, tile, sub_directory)
        if not file_util.exists(tile_dir):
            logger.error("tile_dir not exists: %s" % tile_dir)
            tile_set.add(tile)
            continue

        tmpfiles = file_util.list_files_of(tile_dir, prefix=const.PREFIX_TMP, suffix=const.SUFFIX_TIFTMP,
                                           recursive=False)
        for tmp in tmpfiles:
            logger.warning("tile: %s, tile_dir: %s, remove tmp files: %s" % (tile, tile_dir, tmpfiles))
            file_util.rmdir(tmp)

        is_success = True
        for i in np.arange(start_month, end_month + 1, 1):
            for band in const.S2_SR_LIST:
                suffix = "%02d.%s.tif" % (i, band)
                files = file_util.list_files(tile_dir, suffix, recursive=False)
                if len(files) == 0:
                    is_success = False
                    tile_set.add(tile)
                    logger.error("Band not found, tile: %s, suffix: %s" % (tile, suffix))

        # find flags
        flags = file_util.list_files(tile_dir, const.SUFFIX_INTERPOLATION_SUCCESS, recursive=False)
        if not is_success:
            logger.error("unfinished, tile: %s, remove flags if exist: %s" % (tile, flags))
            for flag in flags:
                file_util.rmdir(flag)
        else:
            if len(flags) == 0:
                logger.info("done but no flags found, tile: %s, create a flag" % tile)
                file_util.touch_file_with_timestamp(tile_dir, const.SUFFIX_INTERPOLATION_SUCCESS)
            else:
                logger.info("done, tile: %s, flags: %s" % (tile, flags))

    if len(tile_set) > 0:
        logger.error("all unfinished tile_set (%s): %s " % (len(tile_set), sorted(tile_set)))


def main():
    parser = argparse.ArgumentParser(description="check if utm tiles composite interpolation is done")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir containing tiles")
    parser.add_argument("-ts",
                        "--tiles",
                        nargs='+',
                        required=True,
                        help="utm tiles")
    parser.add_argument("-subdir",
                        "--sub_directory",
                        required=True,
                        help="sub directory name in each tile")
    parser.add_argument("-start_month",
                        "--start_month",
                        type=int,
                        required=True,
                        help="start month")
    parser.add_argument("-end_month",
                        "--end_month",
                        type=int,
                        required=True,
                        help="end month")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles = args.tiles
    sub_directory = args.sub_directory
    start_month = args.start_month
    end_month = args.end_month

    do(indir, tiles, sub_directory, start_month, end_month)


if __name__ == '__main__':
    try:
        logger.info("check_interpolation_status starting...")
        begin_time = datetime.now()
        main()
        logger.info("check_interpolation_status all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)

