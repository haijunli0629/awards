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

from awards.common import const
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(indir, tiles):
    tile_set = set()

    tmpfiles = file_util.list_files_of(indir, prefix=const.PREFIX_TMP, suffix=const.SUFFIX_TIFTMP,
                                       recursive=False)
    for tmp in tmpfiles:
        logger.warning("indir: %s, remove tmp files: %s" % (indir, tmpfiles))
        file_util.rmdir(tmp)

    for tile in tiles:
        files = file_util.list_files_start_with(indir, tile, recursive=False)
        cnt = len(files)
        if cnt > 1:
            raise ValueError("Multiple files found, tile: %s, files: %s" % (tile, files))
        if cnt == 0:
            logger.error("unfinished, no file found, tile: %s" % tile)
            tile_set.add(tile)
        else:
            logger.info("done, tile: %s, file found: %s" % (tile, files))

    if len(tile_set) > 0:
        logger.error("all unfinished tiles: %s " % sorted(tile_set))


def main():
    parser = argparse.ArgumentParser(description="check if tiles has been predicted successfully")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of predicted results")
    parser.add_argument("-ts",
                        "--tiles",
                        nargs='+',
                        required=True,
                        help="utm tiles")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    tiles = args.tiles

    do(indir, tiles)


if __name__ == '__main__':
    try:
        logger.info("check_pred_status starting...")
        begin_time = datetime.now()
        main()
        logger.info("check_pred_status all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
