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

import numpy as np

from awards.common import const
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(indir, tiles, sub_directory, start_month, end_month):
    band_tile_set = set()
    all_obs_tile_set = set()
    valid_obs_tile_set = set()
    band_list = const.S2_SR_LIST
    band_list.append(const.STR_META_DOY)
    for tile in tiles:
        tile_dir = "%s/%s/%s" % (indir, tile, sub_directory)
        if not file_util.exists(tile_dir):
            logger.error("tile_dir not exists: %s" % tile_dir)
            continue

        tmpfiles = file_util.list_files_of(tile_dir, prefix=const.PREFIX_TMP, suffix=const.SUFFIX_TIFTMP,
                                           recursive=False)
        for tmp in tmpfiles:
            logger.warning("tile: %s, tile_dir: %s, remove tmp files: %s" % (tile, tile_dir, tmpfiles))
            file_util.rmdir(tmp)

        is_success = True
        for i in np.arange(start_month, end_month + 1, 1):
            for band in band_list:
                # 44TML/1m.10m/44TML.CF_1_Month.10m.2019.04.AllObs.tif
                suffix = "%02d.%s.tif" % (i, band)
                files = file_util.list_files(tile_dir, suffix, recursive=False)  # list all band file paths
                if len(files) == 0:
                    is_success = False
                    band_tile_set.add(tile)
                    logger.error("Band not found, tile: %s, suffix: %s" % (tile, suffix))

            suffix = "%02d.%s.tif" % (i, const.STR_ALL_OBS)
            files = file_util.list_files(tile_dir, suffix, recursive=False)  # list all band file paths
            if len(files) == 0:
                is_success = False
                all_obs_tile_set.add(tile)
                logger.error("AllObs not found, tile: %s, suffix: %s" % (tile, suffix))

            suffix = "%02d.%s.tif" % (i, const.STR_VALID_OBS)
            files = file_util.list_files(tile_dir, suffix, recursive=False)  # list all band file paths
            if len(files) == 0:
                is_success = False
                valid_obs_tile_set.add(tile)
                logger.error("ValidObs not found, tile: %s, suffix: %s" % (tile, suffix))
        # find flags
        flags = file_util.list_files(tile_dir, const.SUFFIX_COMPOSITE_SUCCESS, recursive=False)
        if not is_success:
            logger.error("unfinished, tile: %s, remove flags if exist: %s" % (tile, flags))
            for flag in flags:
                file_util.rmdir(flag)
        else:
            if len(flags) == 0:
                logger.info("done but no flags found, tile: %s, create a flag" % tile)
                file_util.touch_file_with_timestamp(tile_dir, const.SUFFIX_COMPOSITE_SUCCESS)
            else:
                logger.info("done, tile: %s, flags: %s" % (tile, flags))

    if len(band_tile_set) > 0:
        logger.error("all unfinished band_tile_set (%s)     : %s " %
                     (len(band_tile_set), sorted(band_tile_set)))
    if len(all_obs_tile_set) > 0:
        logger.error("all unfinished all_obs_tile_set (%s)  : %s " %
                     (len(all_obs_tile_set), sorted(all_obs_tile_set)))
    if len(valid_obs_tile_set) > 0:
        logger.error("all unfinished valid_obs_tile_set (%s): %s " %
                     (len(valid_obs_tile_set), sorted(valid_obs_tile_set)))


def main():
    parser = argparse.ArgumentParser(description="check if utm tiles composite is done")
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
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)

