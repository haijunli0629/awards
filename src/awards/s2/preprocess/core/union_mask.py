#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# mask file
# 0 - clear
# 1 - cloud
# 255 - nodata
#


import argparse
import logging
import sys

from awards.common import func
from awards.util import file_util

logger = logging.getLogger(__name__)
NODATA = 0
dtype='Byte'
basic_cmd = 'gdal_calc.py --overwrite --quiet --format=gtiff --type=%s --NoDataValue=255 --hideNoData ' \
       '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" ' % dtype


def do(mask1, mask2, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    func.mkdir_for_file(outfile)
    logger.debug("union_msk, mask1: %s, mask2: %s, outfile: %s" % (mask1, mask2, outfile))

    # preserve 255 (nodata) from either mask; otherwise 1 if either mask flags cloud, else 0
    expression = "numpy.where(logical_or(A == 255, B == 255), 255, numpy.where(logical_or(A == 1, B == 1), 1, 0))"
    cmd_args = '-A %s -B %s --outfile=%s --calc="%s"' % (mask1, mask2, outfile, expression)
    cmd = [basic_cmd + cmd_args]
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="union mask from mask1 and mask2")
    parser.add_argument("-i1",
                        "--mask1",
                        required=True,
                        help="input file of SCL cloud mask")
    parser.add_argument("-i2",
                        "--mask2",
                        required=True,
                        help="input file of additional cloud mask from tests")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    mask1 = args.mask1
    mask2 = args.mask2
    outfile = args.outfile

    do(mask1, mask2, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
