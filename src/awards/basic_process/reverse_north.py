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

from awards.common import func, gdal_func

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile):
    func.mkdir_for_file(outfile)
    logger.debug("infile: %s, outfile: %s" % (infile, outfile))

    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates(infile)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    # exchange uly and ury to reverse north direction
    bound = [ulx, lry, lrx, uly]
    options = gdal.TranslateOptions(format="GTiff", outputBounds=bound, creationOptions=co)
    gdal.Translate(srcDS=infile, destName=outfile, options=options)


def main():
    parser = argparse.ArgumentParser(description="reverse north direction for GeoTiff")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile

    do(infile, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
