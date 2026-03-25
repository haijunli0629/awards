#!/usr/bin/env python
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

from awards.common import func, yml_logging
from awards.util import file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, resolution, outfile):
    logger.debug("infile: %s, resolution: %s, outfile: %s" % (infile, resolution, outfile))
    func.mkdir_for_file(outfile)

    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.WarpOptions(format="GTiff", dstSRS="+proj=latlong", resampleAlg="near",
                               xRes=resolution, yRes=resolution, options=['-overwrite'], creationOptions=co)
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)


def main():
    parser = argparse.ArgumentParser(description="convert to geographic projection in degree resolution")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    resolution = args.resolution
    with_overwrite = args.with_overwrite

    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist, outfile: {outfile}")
        return

    do(infile, resolution, outfile)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()
        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
