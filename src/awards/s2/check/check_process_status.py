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
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)




def do(indir, tiles, year, months):
    fmt_months = []
    for month in months:
        fmt_months.append("%02d" % month)

    tile_set = set()
    for tile in tiles:
        tile_dir = "%s/%s" % (indir, tile)
        if not file_util.exists(tile_dir):
            logger.error("tile_dir not exists: %s" % tile_dir)
            continue

        safe_dirs = file_util.list_dirs(tile_dir, SAFE_SUFFIX, recursive=False)
        if len(safe_dirs) == 0:
            logger.error("no safe dirs found in tile_dir: %s" % tile_dir)
            continue

        tile = file_util.get_filename_in_path(tile_dir)

        for safe_dir in safe_dirs:
            safe = file_util.get_filename_in_path(safe_dir)
            cur_year = S2SafeDirUtil.parse_year(safe)
            cur_month = S2SafeDirUtil.parse_month(safe)
            if cur_year != year and cur_month not in fmt_months:
                logger.warning("safe: %s, not target year (%s) and months (%s), skip." % (safe, year, months))
                continue

            tmpfiles = file_util.list_files_of(safe_dir, prefix=const.PREFIX_TMP, suffix=const.SUFFIX_TIFTMP,
                                               recursive=False)
            for tmp in tmpfiles:
                logger.warning("tile: %s, tile_dir: %s, remove tmp files: %s" % (tile, tile_dir, tmpfiles))
                file_util.rmdir(tmp)

            flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_ALL_SUCCESS, recursive=False)
            if len(flags) > 0:
                flag = file_util.get_filename_in_path(flags[-1])
                logger.info("process status: success, tile: %s, safe: %s, latest flag: %s" % (tile, safe, flag))
            else:
                tile_set.add(tile)
                logger.error("process status: unfinished, tile: %s, safe: %s, no flag found" % (tile, safe))

    if len(tile_set) > 0:
        logger.error("process status, all unfinished tiles: %s " % sorted(tile_set))


def main():
    parser = argparse.ArgumentParser(description="check if SAFE tiles in utm tile dir has been processed successfully")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of utm tiles as sub-dir")
    parser.add_argument("-ts",
                        "--tiles",
                        nargs='+',
                        required=True,
                        help="utm tiles")
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="year to check")
    parser.add_argument("-m",
                        "--months",
                        type=int,
                        nargs='+',
                        required=True,
                        help="months list to check")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    tiles = args.tiles
    year = args.year
    months = args.months

    logger.info("indir: %s, tiles: %s, year: %s, months: %s" % (indir, tiles, year, months))
    do(indir, tiles, year, months)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
