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
import os
import sys

from awards.common import const
from awards.common.const import R10M, R20M, R60M, SAFE_SUFFIX
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(indir):
    safe_dirs = file_util.list_dirs(indir, SAFE_SUFFIX, recursive=False)
    tile = file_util.get_filename_in_path(indir)
    tile_set = set()
    for safe_dir in safe_dirs:
        is_download = True
        safe = file_util.get_filename_in_path(safe_dir)
        subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
        for resolution in [R10M, R20M, R60M]:
            jp2_dir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, resolution)
            gstmp_files = file_util.list_files(jp2_dir, const.SUFFIX_GSTMP, recursive=False)
            if len(gstmp_files) > 0:
                is_download = False
                break

        if not is_download:
            tile_set.add(tile)
            logger.error("tile: %s, safe: %s, gstmp_files: %s" % (tile, safe, gstmp_files))

    if len(tile_set) > 0:
        logger.error("all tiles containing gstmp files: %s " % sorted(tile_set))


def main():
    parser = argparse.ArgumentParser(description="check if SAFE tiles in utm tile dir has been downloaded successfully")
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
