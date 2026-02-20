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

from awards.common import func
from awards.util import file_util, morph_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def _do(infile, outfile, n_pixel, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip...")
        return
    func.mkdir_for_file(outfile)
    logger.info("infile: %s, n_pixel: %s, outfile: %s" % (infile, n_pixel, outfile))
    morph_util.dilate(infile, outfile, kernel=np.ones((n_pixel, n_pixel), np.uint8))


def do(indir, outdir, n_pixel):
    infiles = file_util.list_files(indir, ".tif", recursive=False)
    for infile in infiles:
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"
        _do(infile, outfile, n_pixel)


def main():
    parser = argparse.ArgumentParser(description="erode operation for tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input file")
    parser.add_argument("-n",
                        "--n_pixel",
                        required=False,
                        type=int,
                        default=5,
                        help="number of pixels to erode")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    n_pixel = args.n_pixel

    do(indir, outdir, n_pixel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
