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

import numpy as np
from osgeo import gdal

from awards.common import func, yml_logging
from awards.util import file_util, morph_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile, n_pixel, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip...")
        return
    func.mkdir_for_file(outfile)
    logger.debug("infile: %s, n_pixel: %s, outfile: %s" % (infile, n_pixel, outfile))
    morph_util.dilate(infile, outfile, kernel=np.ones((n_pixel, n_pixel), np.uint8))


def main():
    parser = argparse.ArgumentParser(description="dilate operation for tiff")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-n",
                        "--n_pixel",
                        required=False,
                        type=int,
                        default=5,
                        help="number of pixels to dilate")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    n_pixel = args.n_pixel

    do(infile, outfile, n_pixel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
