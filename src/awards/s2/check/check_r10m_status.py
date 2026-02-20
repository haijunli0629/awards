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

from awards.basic_process import validate_tiff
from awards.common import const
from awards.common.const import SAFE_SUFFIX
from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


resolution = "10m"


def _check_in_safe_dir(safe_dir):
    safe = file_util.get_filename_in_path(safe_dir)
    tile = S2SafeDirUtil.parse_tile(safe)
    is_success = True
    for band in const.S2_SR_LIST:
        # T51TYN_20190506T022551_B02_10m.tif
        suffix = "_{0}_{1}.tif".format(band, resolution)
        files = file_util.list_files(safe_dir, suffix, recursive=True)  # list all band file paths
        if len(files) == 0:
            is_success = False
            logger.error("SR tif not found, tile: %s, safe: %s, band: %s" % (tile, safe, band))
        # validate tiff
        for file in files:
            is_valid = validate_tiff.do(file)
            if not is_valid:
                is_success = False
                logger.error("invalid SR tif: %s, removing..." % file)
                file_util.rmdir(file)

    for cld in const.STR_CLD_LIST:
        suffix = "_{0}_{1}.tif".format(cld, resolution)
        files = file_util.list_files(safe_dir, suffix, recursive=True)  # list all band file paths
        if len(files) == 0:
            is_success = False
            logger.error("cld tif not found, tile: %s, safe: %s, cld: %s" % (tile, safe, cld))
        # validate tiff
        for file in files:
            is_valid = validate_tiff.do(file)
            if not is_valid:
                is_success = False
                logger.error("invalid cld tif: %s, removing..." % file)
                file_util.rmdir(file)

    if not is_success:
        pro_flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_ALL_SUCCESS, recursive=False)
        valid_flags = file_util.list_files(safe_dir, const.SUFFIX_VALID_R10M_SUCCESS, recursive=False)
        logger.error("unfinished, tile: %s, safe: %s, remove flags if exist: %s, %s" %
                     (tile, safe, pro_flags, valid_flags))
        for flag in pro_flags:
            file_util.rmdir(flag)
        for flag in valid_flags:
            file_util.rmdir(flag)
    else:
        pro_flag = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_ALL_SUCCESS)
        valid_flag = file_util.touch_file_with_timestamp(safe_dir, const.SUFFIX_VALID_R10M_SUCCESS)
        logger.info("tile: %s, safe: %s, processed and valid, create flags: %s, %s" %
                    (tile, safe, pro_flag, valid_flag))

    return is_success, tile


def do(indir):
    safe_dirs = file_util.scan_dirs(indir, suffix=SAFE_SUFFIX, recursive=False)
    if len(safe_dirs) == 0:
        logger.error("no safe dirs found in indir: %s" % indir)
        return

    tile_set = set()
    for safe_dir in safe_dirs:
        is_success, tile = _check_in_safe_dir(safe_dir)
        if not is_success:
            tile_set.add(tile)

    if len(tile_set) > 0:
        logger.error("r10m status, all unfinished tiles: %s " % sorted(tile_set))


def main():
    parser = argparse.ArgumentParser(description="check if SAFE tiles (R10m/out) in utm tile dir has been processed "
                                                 "successfully")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of one tile which contains SAFE dirs")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir

    do(indir)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
