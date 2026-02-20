#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/04/06 08:26
#
#
# !/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/04/05 16:28
#
#
# !/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
#

import argparse
import logging
import sys
from datetime import datetime

from osgeo import gdal

from awards.common import gdal_func
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile, with_overwrite=False, with_round_bnd=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exists: {outfile}")
        return

    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates(infile)
    if with_round_bnd:
        ulx = round(ulx)
        lry = round(lry)
        lrx = round(lrx)
        uly = round(uly)
    outputBounds = [ulx, uly, lrx, lry]
    logger.info(f"outputBounds: {outputBounds}")

    co = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.TranslateOptions(format="GTiff", srcWin=[2, 2, 4000, 4000], creationOptions=co,
                                    outputBounds=outputBounds)
    gdal.Translate(srcDS=infile, destName=outfile, options=options)


def main():
    parser = argparse.ArgumentParser(description="remove bufferred 2 pixel, 4004x4004 -> 4000x4000")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(infile, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("remove_buf_pix starting...")
        begin_time = datetime.now()
        main()
        logger.info("remove_buf_pix all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
