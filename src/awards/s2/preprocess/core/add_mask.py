#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# build cloud mask from SR by tests
#
# 1. whiteness < 0.3
# 2. nir_swir_ratio > 1.4
#
# Gomez-Chova, L., Camps-Valls, G., Galpe-Maravilla, J., Guanter, L., & Moreno, J. (2007).
# Cloud-screening algorithm for ENVISAT/MERIS multispectral images. Geoscience
# and Remote Sensing, 45(12), 2 4105–4118
#
# Irish, R. (2000). Landsat-7 automatic cloud cover assessment algorithms for multispectral, hyperspectral,
# and ultraspectral imagery. The International Society for Optical
# Engineering, 4049, 348–355
#
# Zhu, Z. and C. E. Woodcock (2012). "Object-based cloud and cloud shadow detection in Landsat imagery."
# Remote Sensing of Environment 118: 83-94.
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

import numpy as np
import pandas as pd
from osgeo import gdal

from awards.common import const, func, gdal_func
from awards.common.img import Jp2ImgSpace

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(jp2_indir, resolution, outfile):
    func.mkdir_for_file(outfile)
    logger.debug("build_add_msk, jp2_indir: %s, resolution: %s, outfile: %s" % (jp2_indir, resolution, outfile))
    jp2_img_space = Jp2ImgSpace(jp2_indir, resolution)

    arr_blue = gdal_func.readFile2Arr1d(jp2_img_space.blue, 1)
    arr_green = gdal_func.readFile2Arr1d(jp2_img_space.green, 1)
    arr_red = gdal_func.readFile2Arr1d(jp2_img_space.red, 1)
    arr_nir = gdal_func.readFile2Arr1d(jp2_img_space.nnir, 1)  # 20m jp2 only provides B8A - NNIR
    arr_swir1 = gdal_func.readFile2Arr1d(jp2_img_space.swir1, 1)
    arr_swir2 = gdal_func.readFile2Arr1d(jp2_img_space.swir2, 1)

    df = pd.DataFrame()
    df['blue'] = arr_blue.astype(np.float64)
    df['green'] = arr_green.astype(np.float64)
    df['red'] = arr_red.astype(np.float64)
    df['nir'] = arr_nir.astype(np.float64)
    df['swir1'] = arr_swir1.astype(np.float64)
    df['swir2'] = arr_swir2.astype(np.float64)
    df['cloud'] = np.zeros((len(arr_blue, ),), dtype=np.uint8)
    # calculate whiteness
    arr_mean_vis = (df['blue'] + df['green'] + df['red']) / 3.0
    df['mean_vis'] = arr_mean_vis
    valid_vis = arr_mean_vis != 0
    df['whiteness'] = np.where(
        valid_vis,
        np.divide(np.abs(df['blue'] - arr_mean_vis), arr_mean_vis, out=np.full_like(arr_mean_vis, np.nan), where=valid_vis)
        + np.divide(np.abs(df['green'] - arr_mean_vis), arr_mean_vis, out=np.full_like(arr_mean_vis, np.nan), where=valid_vis)
        + np.divide(np.abs(df['red'] - arr_mean_vis), arr_mean_vis, out=np.full_like(arr_mean_vis, np.nan), where=valid_vis),
        np.nan,
    )
    # calculate ratio of nir/swir1
    valid_swir1 = df['swir1'] != 0
    df['nir_swir_ratio'] = np.divide(df['nir'], df['swir1'], out=np.full_like(arr_mean_vis, np.nan), where=valid_swir1)
    # test for cloud
    df_cld = df[(df['whiteness'] < const.LIMIT_WHITENESS) & (df['nir_swir_ratio'] > const.LIMIT_NIR_SWIR_RATIO)]
    # assign as cloud
    df.loc[df_cld.index, 'cloud'] = 1
    # preserve nodata where optical inputs are all zero
    nodata_mask = (df['blue'] == 0) & (df['green'] == 0) & (df['red'] == 0)
    df.loc[nodata_mask, 'cloud'] = 255
    # write tif
    ds = gdal.Open(jp2_img_space.blue)
    geos = ds.GetGeoTransform()
    proj = ds.GetProjection()
    dataType = gdal.GDT_Byte
    noData = 255
    res_comp = df['cloud'].to_numpy().astype(np.uint8)
    arr_out_se_2d = np.reshape(res_comp, (ds.RasterYSize, ds.RasterXSize))
    gdal_func.writeArr2Tif(outfile, arr_out_se_2d, 1, noData, dataType, geos, proj)


def main():
    parser = argparse.ArgumentParser(description="generate additional mask from SR images via tests")
    parser.add_argument("-i",
                        "--indir_jp2",
                        required=True,
                        help="input dir of jp2")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir_jp2 = args.indir_jp2
    resolution = args.resolution
    outfile = args.outfile

    do(indir_jp2, resolution, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
