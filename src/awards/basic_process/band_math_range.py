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

from osgeo import gdal

from awards.common import const, func, yml_logging

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile, min_val=None, max_val=None, dtype=None, nodata=None):
    if min_val is None:
        min_val = 0
    if max_val is None:
        max_val = 10000
    if dtype is None:
        dtype = const.Int16
    if nodata is None:
        nodata = const.Int16_NoData

    logger.debug("band_math_range, min: %s, max: %s, dtype: %s, infile: %s, outfile: %s" %
                 (min_val, max_val, dtype, infile, outfile))
    func.mkdir_for_file(outfile)
    basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=%s --NoDataValue=%s ' \
                '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" ' % (dtype, nodata)
    expression = "A * logical_and( A>= %s, A <= %s)" % (min_val, max_val)
    cmd_args = '-A "%s" --outfile="%s" --calc="%s"' % (infile, outfile, expression)
    cmd = [basic_cmd + cmd_args]
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="band math with min/max thresholds")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-min",
                        "--min",
                        type=int,
                        required=False,
                        help="min value, default: 0")
    parser.add_argument("-max",
                        "--max",
                        type=int,
                        required=False,
                        help="max value, default: 10000")
    parser.add_argument("-t",
                        "--dtype",
                        required=False,
                        help="data type, default: Int16")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    outfile = args.outfile
    min = args.min
    max = args.max
    dtype = args.dtype

    do(infile, outfile, min, max, dtype)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
