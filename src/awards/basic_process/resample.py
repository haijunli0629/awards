#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# mask file
# 0 - clear
# 1 - cloud
# 255 - nodata
#



import argparse
import logging
import sys

from osgeo import gdal

from awards.common import func, yml_logging
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, resolution, outfile, method='nearest', with_overwrite=False, nodata=None):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    func.mkdir_for_file(outfile)
    logger.debug("resample, infile: %s, resolution: %s, outfile: %s" % (infile, resolution, outfile))

    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    if nodata is not None:
        options = gdal.TranslateOptions(format="GTiff", resampleAlg=method,
                                        xRes=resolution, yRes=resolution, creationOptions=co,
                                        noData=nodata)
    else:
        options = gdal.TranslateOptions(format="GTiff", resampleAlg=method,
                                        xRes=resolution, yRes=resolution, creationOptions=co)
    gdal.Translate(srcDS=infile, destName=outfile, options=options)


def do_by_cmd(infile, resolution: int, outfile):
    func.mkdir_for_file(outfile)
    logger.debug("resample, infile: %s, resolution: %s, outfile: %s" % (infile, resolution, outfile))
    cmd = ["gdal_translate -of GTiff -r nearest -co BIGTIFF=YES -co COMPRESS=LZW -co PREDICTOR=2 -co TILED=YES "
           "-tr %s %s %s %s" % (resolution, resolution, infile, outfile)]
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="resample tif file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=True,
                        help="target resolution")
    parser.add_argument("-m",
                        "--method",
                        required=False,
                        default='nearest',
                        help="resample method")
    parser.add_argument("-nodata",
                        "--nodata",
                        type=float,
                        required=False,
                        help="no data value")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    resolution = args.resolution
    method = args.method
    with_overwrite = args.with_overwrite
    nodata = args.nodata

    do(infile, resolution, outfile, method, with_overwrite, nodata)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
