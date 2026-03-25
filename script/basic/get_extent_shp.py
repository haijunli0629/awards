#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import argparse
import logging
import sys

from osgeo import gdal

from awards.common import gdal_func, yml_logging

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def main():
    parser = argparse.ArgumentParser(description="clip tif file by shapefile")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates_shp(infile)
    logger.info(f"infile: {infile}")
    logger.info(f"extent, xmin: {xmin}, ymin: {ymin}, xmax: {xmax}, ymax: {ymax}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)

