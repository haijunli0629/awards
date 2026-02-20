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

from awards.common import func, gdal_func

logger = logging.getLogger(__name__)
gdal.UseExceptions()
gdal.UseExceptions()


def do(infile, resolution, ref_shp, outfile):
    logger.debug("geo_proj_shp_ext, infile: %s, resolution: %s, outfile: %s" % (infile, resolution, outfile))
    func.mkdir_for_file(outfile)
    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates_shp(ref_shp)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.WarpOptions(format="GTiff", dstSRS="+proj=latlong", resampleAlg="near",
                               outputBounds=(xmin, ymin, xmax, ymax),
                               xRes=resolution, yRes=resolution,
                               options=['-overwrite'], creationOptions=co)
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
    parser.add_argument("-shp",
                        "--ref_shapefile",
                        required=True,
                        help="reference shapefile for output bounds")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    ref_shapefile = args.ref_shapefile
    outfile = args.outfile
    resolution = args.resolution

    do(infile, resolution, ref_shapefile, outfile)


if __name__ == '__main__':
    try:
        logger.info("geo_proj_ref_shp starting...")
        begin_time = datetime.now()
        main()
        logger.info("geo_proj_ref_shp all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
