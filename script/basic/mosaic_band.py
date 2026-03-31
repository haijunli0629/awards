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

from osgeo import gdal

from awards.basic_process import mosaic_band
from awards.common import yml_logging
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def main():
    parser = argparse.ArgumentParser(description="mosaic for a single band")
    parser.add_argument("-i",
                        "--infiles",
                        nargs='+',
                        required=False,
                        help="input files")
    parser.add_argument("-f",
                        "--list_file",
                        required=False,
                        help="a file containing a list of input files")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument("--without-average",
                        dest="is_average",
                        action='store_false',
                        help="whether to use average values for overlapping pixels, default is True")
    parser.add_argument("--without-overviews",
                        dest="is_overviews",
                        action='store_false',
                        help="whether to generate overviews, default is True")
    parser.add_argument("-xRes",
                        "--xRes",
                        required=False,
                        type=float,
                        default=0,
                        help="x resolution of outfile")
    parser.add_argument("-yRes",
                        "--yRes",
                        required=False,
                        type=float,
                        default=0,
                        help="y resolution of outfile")
    parser.add_argument("-nodata",
                        "--nodata",
                        type=int,
                        required=False,
                        help="no data value")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infiles = args.infiles
    list_file = args.list_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    is_overviews = args.is_overviews
    is_average = args.is_average
    xRes = args.xRes
    yRes = args.yRes
    noData = args.nodata

    if infiles is not None and len(infiles) > 0 and list_file is not None:
        raise ValueError(f"the parameter [infiles]{infiles} and [list_file] ({list_file}) should not be provided both!")

    if infiles is None and list_file is None:
        raise ValueError(f"one of the the parameters [infiles]{infiles} and [list_file] ({list_file}) should not be provided!")

    if list_file is not None:
        infiles = file_util.read_file_to_arr(list_file)

    cnt = len(infiles)
    logger.info("infiles count: %s" % cnt)
    for i, infile in enumerate(infiles):
        logger.debug(f"{i + 1}/{cnt}, file:[{infile}]")

    mosaic_band.do_mosaic(infiles, outfile, is_average, is_overviews, with_overwrite, xRes=xRes, yRes=yRes, noData=noData)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()

        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
