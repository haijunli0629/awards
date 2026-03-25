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

from awards.common import func, gdal_func, yml_logging
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, shapefile, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    logger.info("clippping, infile: %s, shapefile: %s, outfile: %s" % (infile, shapefile, outfile))
    func.mkdir_for_file(outfile)
    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates_shp(shapefile)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    # options = gdal.WarpOptions(cropToCutline=True, cutlineDSName=shapefile,
    options = gdal.WarpOptions(cutlineDSName=shapefile,
                               outputBounds=(xmin, ymin, xmax, ymax),
                               options=['-overwrite'], creationOptions=co)
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)
    logger.info(f"clipped, outfile: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="clip tif file by shapefile")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-s",
                        "--shapefile",
                        required=True,
                        help="shapefile")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    shapefile = args.shapefile
    with_overwrite = args.with_overwrite

    if not file_util.exists(infile):
        raise ValueError(f"infile not found: {infile}")

    if not file_util.exists(shapefile):
        raise ValueError(f"shapefile not found: {shapefile}")

    do(infile, shapefile, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)

