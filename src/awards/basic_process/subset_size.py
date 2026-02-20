#!/usr/bin/env python
# coding: utf-8

import argparse
import logging
import sys

import numpy as np

from awards.common import gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(infile, ext_file, outfile, with_overwrite=False):
    logger.info("process infile: %s, outfile: %s" % (infile, outfile))
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile exists: %s, skipping..." % outfile)
            return

    info = ImgBasicInfo(infile)
    ext_info = ImgBasicInfo(ext_file)
    if info.width >= ext_info.width and info.height >= ext_info.height:
        logger.info(f"subset directly, in_dim: {info.dim}, ext_dim: {ext_info.dim}")
        arr1d = gdal_func.readFile2Arr1d(infile, 1, xoff=0, yoff=0, xsize=ext_info.width, ysize=ext_info.height)
        gdal_func.writeArr2TifWithRefFile(ext_file, outfile, arr1d)
    elif info.width <= ext_info.width and info.height <= ext_info.height:
        logger.info(f"fill with nodata, in_dim: {info.dim}, ext_dim: {ext_info.dim}")
        arr2d = gdal_func.readFile2Arr(infile)
        delta_width = ext_info.width - info.width
        delta_height = ext_info.height - info.height

        delta_arr = np.full((ext_info.height, delta_width), info.nodata)
        arr2d_res = np.hstack([arr2d, delta_arr])

        delta_arr = np.full((delta_height, ext_info.width), info.nodata)
        arr2d_res = np.vstack([arr2d_res, delta_arr])

        arr1d = arr2d_res.flatten()  # reshape array to 1d
        gdal_func.writeArr2TifWithRefFile(ext_file, outfile, arr1d, gdal_dtype=info.gdal_dtype, noData=info.nodata)
    else:
        raise ValueError(f"unsupported due to too large differences, in_dim: {info.dim}, ext_dim: {ext_info.dim}")


def main():
    parser = argparse.ArgumentParser(description="remove tandem aspect/slope 5-pixels buffer in 4 direction")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-ext_file",
                        "--ext_file",
                        required=True,
                        help="extent file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    ext_file = args.ext_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(infile, ext_file, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
