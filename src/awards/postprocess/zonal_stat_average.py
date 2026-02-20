#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0


def do(infile, outfile, out_resolution, with_overwrite=False):
    logger.info(f"infile: {infile}")
    info = ImgBasicInfo(infile)
    width = info.width
    height = info.height

    xsize = int(out_resolution / 1 * width)
    ysize = int(out_resolution / 1 * height)

    cols = int(width / xsize)
    rows = int(height / ysize)

    cnt = 0
    cnt_all = int(cols * rows)
    logger.info(f"xsize: {xsize}, ysize: {ysize}, out_resolution: {out_resolution}, outfile: {outfile}")

    ave_list = []
    for j in np.arange(0, rows):
        for i in np.arange(0, cols):
            cnt += 1
            xoff = int(xsize * i)
            yoff = int(ysize * j)
            xsize = min(xsize, width - xoff)  # deal with the last batch rows
            ysize = min(ysize, height - yoff)  # deal with the last batch rows

            logger.debug(f"{cnt}/{cnt_all}, xoff: {xoff}, yoff: {yoff}, xsize: {xsize}, ysize: {ysize}")
            arr = gdal_func.readFile2Arr1d(infile, bandIndex=1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            arr[arr < 0] = 0
            average = arr.mean()
            ave_list.append(average)

    arr_out = np.array(ave_list)
    arr_out_2d = np.reshape(arr_out, (rows, cols))

    # reassign the geos
    geos = list(info.geos)
    geos[1] = out_resolution
    geos[5] = -out_resolution
    geos = tuple(geos)

    noData = const.Float32_NoData
    gdal_dtype = gdal.GDT_Float32
    tiled = False
    proj = info.proj

    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
    else:
        gdal_func.writeArr2Tif(outfile, arr_out_2d, 1, noData, gdal_dtype, geos, proj, tiled)
        logger.info(f"outfile: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="prediction file")
    parser.add_argument("-res",
                        "--out_resolution",
                        required=True,
                        type=float,
                        help="output resolution")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="outfile")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    out_resolution = args.out_resolution
    with_overwrite = args.with_overwrite

    do(infile, outfile, out_resolution, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("zonal_stat_average starting...")
        begin_time = datetime.now()
        main()

        logger.info("zonal_stat_average all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
