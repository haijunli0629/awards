#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# build cloud mask from SCL image
#
# Label Classification
# 0 NO_DATA
# 1 SATURATED_OR_DEFECTIVE
# 2 DARK_AREA_PIXELS
# 3 CLOUD_SHADOWS
# 4 VEGETATION
# 5 BARE_SOILS
# 6 WATER
# 7 CLOUD_LOW_PROBABILITY
# 8 CLOUD_MEDIUM_PROBABILITY
# 9 CLOUD_HIGH_PROBABILITY
# 10 THIN_CIRRUS
# 11 SNOW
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
# default cloud labels: shadow, low/medium/high prob, thin cirrus, snow
# 1  SC_SATURATED_DEFECTIVE
# 2  SC_DARK_FEATURE_SHADOW
# 3  cloud shadows
# 7  cloud low prob / unclasified
# 8  cloud medium prob
# 9  cloud high prob
# 10 thin cirrus
# 11 snow
CLOUD_LABELS = [1, 2, 3, 7, 8, 9, 10, 11]
NODATA = 0
dtype='Byte'
basic_cmd = 'gdal_calc.py --overwrite --quiet --format=gtiff --type=%s ' \
       '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" ' % dtype


def do(infile, outfile, cloud_labels=None, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return

    if cloud_labels is None:
        cloud_labels = CLOUD_LABELS
    func.mkdir_for_file(outfile)

    logger.debug("build_msk, infile: %s, outfile: %s, cloud_labels: %s" % (infile, outfile, cloud_labels))

    expression = "1 * (numpy.isin(A, {0})) + 255 * (A == {1})".format(cloud_labels, NODATA)
    cmd_args = '-A %s --outfile=%s --calc="%s"' % (infile, outfile, expression)
    cmd = [basic_cmd + cmd_args]
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="generate mask from SCL")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-l",
                        "--cloud_labels",
                        nargs='+',
                        type=int,
                        required=False,
                        help="cloud label list, separate by whitespace")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    cloud_labels = args.cloud_labels

    do(infile, outfile, cloud_labels)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
