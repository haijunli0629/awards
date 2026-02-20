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

from awards.common import const
from awards.common.const import SAFE_SUFFIX
from awards.util import file_util

logger = logging.getLogger(__name__)


resolution = "10m"


def do(indir):
    safe_dirs = file_util.list_dirs(indir, SAFE_SUFFIX, recursive=False)
    if len(safe_dirs) == 0:
        logger.error("no safe dirs found in indir: %s" % indir)
        return

    tile = file_util.get_filename_in_path(indir)
    for safe_dir in safe_dirs:
        safe = file_util.get_filename_in_path(safe_dir)
        for band in const.S2_SR_LIST:
            # T51TYN_20190506T022551_B02_10m.tif
            suffix = "_{0}_{1}.tif".format(band, resolution)
            files = file_util.list_files(safe_dir, suffix, recursive=True)  # list all band file paths
            if len(files) == 0:
                logger.error("SR tif not found, tile: %s, safe: %s, band: %s" % (tile, safe, band))
                flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_ALL_SUCCESS, recursive=False)
                logger.error("unfinished, tile: %s, safe: %s, remove flags if exist: %s" % (tile, safe, flags))
                for flag in flags:
                    file_util.rmdir(flag)
                return

        for cld in const.STR_CLD_LIST:
            suffix = "_{0}_{1}.tif".format(cld, resolution)
            files = file_util.list_files(safe_dir, suffix, recursive=True)  # list all band file paths
            if len(files) == 0:
                logger.error("cld tif not found, tile: %s, safe: %s, cld: %s" % (tile, safe, cld))
                flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_ALL_SUCCESS, recursive=False)
                logger.error("unfinished, tile: %s, safe: %s, remove flags if exist: %s" % (tile, safe, flags))
                for flag in flags:
                    file_util.rmdir(flag)
                return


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
