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

from osgeo import gdal

from awards.basic_process import resample
from awards.common import yml_logging
from awards.util import args_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def main():
    parser = argparse.ArgumentParser(description="resample tif file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="target resolution")
    parser.add_argument("-m",
                        "--method",
                        required=False,
                        default='nearest',
                        help="resample method")
    parser.add_argument("-nodata",
                        "--nodata",
                        required=False,
                        help="no data value")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    resolution = args.resolution
    method = args.method
    with_overwrite = args.with_overwrite
    nodata = args.nodata

    resample.do(infile, resolution, outfile, method, with_overwrite, nodata)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
