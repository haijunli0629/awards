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

from awards.common import func
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


""""
2023/01/16
@deprecated 
we didn't use ${pydir}/basic_process/clip_by_shp.py because the dimensions might be slightly different 
for the clipped corn/soy block maps even we used the same block shapfile for clipping.
"""


def do(infile, shapefile, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    func.mkdir_for_file(outfile)
    logger.debug("infile: %s, shapefile: %s, outfile: %s" % (infile, shapefile, outfile))

    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.WarpOptions(cropToCutline=True, cutlineDSName=shapefile,
                               options=['-overwrite'], creationOptions=co, format="GTiff")
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)
    # shutil.copyfile(outfile, outfile)
    # os.chmod(outfile, 0o644)
    logger.debug("clip done...")


def main():
    parser = argparse.ArgumentParser(description="clip tif file by shapefile, cropToCutline")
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

    do(infile, shapefile, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
