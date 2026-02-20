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

from awards.common.const import SAFE_SUFFIX
from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(indir, target_year, target_months):
    logger.info("check download, indir: %s" % indir)
    safes = file_util.list_dirs(indir, SAFE_SUFFIX, recursive=False)
    if safes is None or len(safes) == 0:
        logger.error("no safes found in dir: %s" % indir)
        return

    tile = S2SafeDirUtil.parse_tile(safes[0])
    year_months = []
    for safe in safes:
        year = S2SafeDirUtil.parse_year(safe)
        month = S2SafeDirUtil.parse_month(safe)
        year_months.append((year, month))

    for month in target_months:
        a_tuple = (str(target_year), "%02d" % month)
        if a_tuple not in year_months:
            logger.error("no files found for tile: %s, %s%02d" % (tile, target_year, month))


def main():
    parser = argparse.ArgumentParser(description="check if SAFE tiles downloaded by year and months")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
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
    year = args.year
    months = args.months

    do(indir, year, months)


if __name__ == '__main__':
    try:
        main()
        import sys

        
    except Exception as e:
        logger.exception(e)
        exit(-1)
