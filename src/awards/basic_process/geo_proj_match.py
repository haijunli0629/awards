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

from awards.common import func, gdal_func

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, ref_file, resolution, outfile):
    func.mkdir_for_file(outfile)
    logger.debug("infile: %s, ref_file: %s, resolution: %s, outfile: %s" % (infile, ref_file, resolution, outfile))

    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates(ref_file)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.WarpOptions(dstSRS="+proj=latlong", resampleAlg="near", xRes=resolution, yRes=resolution,
                               outputBounds=(xmin, ymin, xmax, ymax),
                               options=['-overwrite'], creationOptions=co)
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)


def main():
    parser = argparse.ArgumentParser(description="convert to geographic projection in degree resolution and match the "
                                                 "exact extent")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-ref",
                        "--ref_file",
                        required=True,
                        help="reference file, which will be used to match the extent")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    ref_file = args.ref_file
    outfile = args.outfile
    resolution = args.resolution

    do(infile, ref_file, resolution, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
