#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import argparse
import logging
import sys
from datetime import datetime

from awards.util import file_util

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation in MPI")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    out_count_of_files = args.out_count_of_files
    all_tifs = file_util.list_files(indir, ".tif", recursive=False)
    tifs_20m = file_util.list_files(indir, ".20m.tif", recursive=False)
    cnt_10m = len(all_tifs) - len(tifs_20m)
    logger.info(f"cnt_10m: {cnt_10m}, cnt_tif: {len(all_tifs)}, cnt_20m: {len(tifs_20m)}")
    if cnt_10m != out_count_of_files:
        logger.error(f"desired out_cnt ({out_count_of_files}) != cnt_10m ({cnt_10m}), indir: {indir}")


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("tmp_ck_tif_cnt starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("tmp_ck_tif_cnt done, running_time: %s" % running_time)

    except Exception as e:
        logger.exception(e)
        exit(-1)
