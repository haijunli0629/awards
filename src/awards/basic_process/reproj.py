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

from osgeo import gdal

from awards.common import func

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, t_srs, outfile):
    func.mkdir_for_file(outfile)
    logger.debug("infile: %s, t_srs: %s, outfile: %s" % (infile, t_srs, outfile))

    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.WarpOptions(dstSRS=t_srs, options=['-overwrite'], creationOptions=co)
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)


def main():
    parser = argparse.ArgumentParser(description="convert to geographic projection in degree resolution")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-t_srs",
                        "--t_srs",
                        required=True,
                        help="t_srs")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    t_srs = args.t_srs

    do(infile, t_srs, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
