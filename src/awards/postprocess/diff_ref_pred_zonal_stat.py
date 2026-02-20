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
import pandas as pd
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0

"""
generate the difference between reference and prediction
reference code:
    - corn: 1
    - soy: 2
    - other: 0
    - nodata: 255
prediction code:
    - corn: 1
    - soy: 2
    - other: 0
    - nodata: 255
    
Note: replace 255 with 0 for both refrence and prediction images
result code in byte (the first digit is the reference code):
    it is actually the combination of ref/pred code

    - 00 (both other)
    - 01 (Ref: other, Pred: corn), corn commission caused by others
    - 02 (Ref: other, Pred: soy), soy commission caused by others
    - 10 (Ref: corn, Pred: other), corn omission
    - 11 (both corn)
    - 12 (Ref: corn, Pred: soy), corn commission caused by soy
    - 20 (Ref: soy, Pred: other), soy omission
    - 21 (Ref: soy, Pred: corn), soy commission caused by corn
    - 22 (both soy)
"""

COL_REF = "ref"
COL_PRED = "pred"
COL_DIFF = "diff"


def do_bak(tile, diff_file, out_resolution, outdir, with_overwrite):
    info = ImgBasicInfo(diff_file)
    width = info.width
    height = info.height

    xsize = int(out_resolution / 1 * width)
    ysize = int(out_resolution / 1 * height)

    cols = int(width / xsize)
    rows = int(height / ysize)

    cnt = 0
    cnt_all = int(cols * rows)
    df = pd.DataFrame()
    logger.info(f"xsize: {xsize}, ysize: {ysize}, out_resolution: {out_resolution}, outdir: {outdir}")

    for j in np.arange(0, rows):
        for i in np.arange(0, cols):
            cnt += 1
            xoff = int(xsize * i)
            yoff = int(ysize * j)
            xsize = min(xsize, width - xoff)  # deal with the last batch rows
            ysize = min(ysize, height - yoff)  # deal with the last batch rows

            logger.debug(f"{cnt}/{cnt_all}, xoff: {xoff}, yoff: {yoff}, xsize: {xsize}, ysize: {ysize}")
            arr = gdal_func.readFile2Arr1d(diff_file, bandIndex=1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            df[cnt] = arr

    # List of specific target values to count
    target_values = [0, 1, 2, 10, 11, 12, 20, 21, 22]

    # Dictionary to store counts for each column
    count_dict = {}

    # Iterate over each column to calculate count of each target value
    for col in df.columns:
        # Get value counts for the column, reindex to include all target values with zero count if missing
        value_counts = df[col].value_counts().reindex(target_values, fill_value=0)

        # Store the counts directly
        count_dict[col] = value_counts.to_dict()

    # Convert the dictionary to a DataFrame
    cnt_df = pd.DataFrame.from_dict(count_dict, orient='index').fillna(0)

    # calculate the commission/omissions
    cnt_df['sum'] = cnt_df.sum(axis=1)
    cnt_df['cdl_crop_frac'] = (cnt_df[10] + cnt_df[11] + cnt_df[12] + cnt_df[20] + cnt_df[21] + cnt_df[22]) / (cnt_df['sum'])
    cnt_df['corn_omission'] = (cnt_df[10] + cnt_df[12]) / (cnt_df[10] + cnt_df[11] + cnt_df[12])
    cnt_df['corn_commission'] = (cnt_df[1] + cnt_df[21]) / (cnt_df[1] + cnt_df[11] + cnt_df[21])
    cnt_df['soy_omission'] = (cnt_df[20] + cnt_df[21]) / (cnt_df[20] + cnt_df[21] + cnt_df[22])
    cnt_df['soy_commission'] = (cnt_df[2] + cnt_df[12]) / (cnt_df[2] + cnt_df[12] + cnt_df[22])

    cats = ['cdl_crop_frac', 'soy_commission', 'soy_omission', 'corn_commission', 'corn_omission']
    for cat in cats:
        cnt_df[cat] = cnt_df[cat].replace([np.inf, -np.inf], np.nan).fillna(0).values

    # reassign the geos
    geos = list(info.geos)
    geos[1] = out_resolution
    geos[5] = -out_resolution
    geos = tuple(geos)

    noData = const.Float32_NoData
    gdal_dtype = gdal.GDT_Float32
    tiled = False
    proj = info.proj

    for cat in cats:
        arr1d = cnt_df[cat].values
        arr_out = np.reshape(arr1d, (rows, cols))  # np.full((height, width), noData)
        outfile = f"{outdir}/{tile}.{cat}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exist: {outfile}, skip")
        else:
            gdal_func.writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)



def do(tile, diff_file, out_resolution, outdir, with_overwrite):
    info = ImgBasicInfo(diff_file)
    width = info.width
    height = info.height

    xsize = int(out_resolution / 1 * width)
    ysize = int(out_resolution / 1 * height)

    cols = int(width / xsize)
    rows = int(height / ysize)

    cnt = 0
    cnt_all = int(cols * rows)
    df = pd.DataFrame()
    logger.info(f"xsize: {xsize}, ysize: {ysize}, out_resolution: {out_resolution}, outdir: {outdir}")

    for j in np.arange(0, rows):
        for i in np.arange(0, cols):
            cnt += 1
            xoff = int(xsize * i)
            yoff = int(ysize * j)
            xsize = min(xsize, width - xoff)  # deal with the last batch rows
            ysize = min(ysize, height - yoff)  # deal with the last batch rows

            logger.debug(f"{cnt}/{cnt_all}, xoff: {xoff}, yoff: {yoff}, xsize: {xsize}, ysize: {ysize}")
            arr = gdal_func.readFile2Arr1d(diff_file, bandIndex=1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            df[cnt] = arr

    # List of specific target values to count
    target_values = [0, 1, 2, 10, 11, 12, 20, 21, 22]

    # Dictionary to store counts for each column
    count_dict = {}

    # Iterate over each column to calculate count of each target value
    for col in df.columns:
        # Get value counts for the column, reindex to include all target values with zero count if missing
        value_counts = df[col].value_counts().reindex(target_values, fill_value=0)

        # Store the counts directly
        count_dict[col] = value_counts.to_dict()

    # Convert the dictionary to a DataFrame
    cnt_df = pd.DataFrame.from_dict(count_dict, orient='index').fillna(0)

    out_csv = f"{outdir}/{tile}.stat.csv"
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"outfile exist: {out_csv}, skip")
    else:
        cnt_df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.0f')

    # calculate the commission/omissions
    cnt_df['sum'] = cnt_df.sum(axis=1)
    cnt_df['cdl_crop_frac'] = (cnt_df[10] + cnt_df[11] + cnt_df[12] + cnt_df[20] + cnt_df[21] + cnt_df[22]) / (cnt_df['sum'])
    cnt_df['corn_omission'] = (cnt_df[10] + cnt_df[12]) / (cnt_df['sum'])
    cnt_df['corn_commission'] = (cnt_df[1] + cnt_df[21]) / (cnt_df['sum'])
    cnt_df['soy_omission'] = (cnt_df[20] + cnt_df[21]) / (cnt_df['sum'])
    cnt_df['soy_commission'] = (cnt_df[2] + cnt_df[12]) / (cnt_df['sum'])

    cats = ['cdl_crop_frac', 'soy_commission', 'soy_omission', 'corn_commission', 'corn_omission']
    for cat in cats:
        cnt_df[cat] = cnt_df[cat].replace([np.inf, -np.inf], np.nan).fillna(0).values

    # reassign the geos
    geos = list(info.geos)
    geos[1] = out_resolution
    geos[5] = -out_resolution
    geos = tuple(geos)

    noData = const.Float32_NoData
    gdal_dtype = gdal.GDT_Float32
    tiled = False
    proj = info.proj

    for cat in cats:
        arr1d = cnt_df[cat].values
        arr_out = np.reshape(arr1d, (rows, cols))  # np.full((height, width), noData)
        outfile = f"{outdir}/{tile}.{cat}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exist: {outfile}, skip")
        else:
            gdal_func.writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="tile")
    parser.add_argument("-f",
                        "--diff_file",
                        required=True,
                        help="prediction file")
    parser.add_argument("-res",
                        "--out_resolution",
                        required=True,
                        type=float,
                        help="output resolution")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    tile = args.tile
    diff_file = args.diff_file
    out_resolution = args.out_resolution
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do(tile, diff_file, out_resolution, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("diff_ref_pred_zonal_stat starting...")
        begin_time = datetime.now()
        main()

        logger.info("diff_ref_pred_zonal_stat all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
