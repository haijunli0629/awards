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
from awards.common.const import CNT_JP2_R10M, CNT_JP2_R20M, CNT_JP2_R60M, R10M, R20M, R60M
from awards.composite.s2.basic.mpi_band import SAFE_SUFFIX
from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)



CNT_DICT = {
    R10M: CNT_JP2_R10M,
    R20M: CNT_JP2_R20M,
    R60M: CNT_JP2_R60M
}


def check_jp2_cnt(safe_dir, subdir, resolution, tile, safe, target_cnt):
    logger.info("check_jp2_cnt, safe: %s, resolution: %s" % (safe, resolution))
    jp2_dir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, resolution)
    jp2_files = file_util.list_files(jp2_dir, const.SUFFIX_JP2, recursive=False)
    cnt_jp2 = len(jp2_files)
    if cnt_jp2 != target_cnt:
        # the initial files on GCP might not the the exactly same
        logger.warning("tile: %s, safe: %s, jp2_files count (%s) in jp2_dir (%s) should be %s" %
                       (tile, safe, cnt_jp2, jp2_dir, target_cnt))


def do(indir, tiles, year, months):
    fmt_months = []
    for month in months:
        fmt_months.append("%02d" % month)

    tile_set = set()
    for tile in tiles:
        tile_dir = "%s/%s" % (indir, tile)
        if not file_util.exists(tile_dir):
            tile_set.add(tile)
            logger.error("tile_dir not exists: %s" % tile_dir)
            continue

        safe_dirs = file_util.list_dirs(tile_dir, SAFE_SUFFIX, recursive=False)
        safe_dirs = sorted(safe_dirs)
        if len(safe_dirs) == 0:
            logger.error("no safe dirs found in tile_dir: %s" % tile_dir)
            continue

        for safe_dir in safe_dirs:
            is_download = True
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

            if not file_util.exists(safe_dir + "/GRANULE"):
                is_download = False
                logger.error("no GRANULE subdir in tile: %s, safe_dir: %s" % (tile, safe_dir))
            else:
                subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
                if not file_util.exists(safe_dir + "/GRANULE/" + subdir):
                    is_download = False
                    logger.error("no subdir in GRANULE dir of tile: %s, safe_dir: %s" % (tile, safe_dir))
                else:
                    for resolution in [R10M, R20M, R60M]:
                        jp2_dir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, resolution)
                        gstmp_files = file_util.list_files(jp2_dir, const.SUFFIX_GSTMP, recursive=False)
                        if len(gstmp_files) > 0:
                            is_download = False
                            logger.error("tile: %s, safe: %s, gstmp_files: %s, removing..." % (tile, safe, gstmp_files))
                            for gs_tmp in gstmp_files:
                                file_util.rmdir(gs_tmp)
                            break
                        check_jp2_cnt(safe_dir, subdir, resolution, tile, safe, CNT_DICT[resolution])

            flags = file_util.list_files(safe_dir, const.SUFFIX_DOWNLOAD_SUCCESS, recursive=False)
            if not is_download:
                tile_set.add(tile)
                logger.error("download status: unfinished, tile: %s, safe: %s, remove existed flags: %s" %
                             (tile, safe, flags))
                for flag in flags:
                    file_util.rmdir(flag)
            else:
                if len(flags) > 0:
                    flag = file_util.get_filename_in_path(flags[-1])
                    logger.info("download status: success, tile: %s, safe: %s, latest flag: %s" % (tile, safe, flag))
                else:
                    logger.warning("download status: success, tile: %s, safe: %s, no flag found, create a flag" %
                                   (tile, safe))
                    file_util.touch_file_with_timestamp(safe_dir, const.SUFFIX_DOWNLOAD_SUCCESS)

    if len(tile_set) > 0:
        logger.error("all unfinished tiles: %s " % sorted(tile_set))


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
