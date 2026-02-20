#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#

import argparse
import collections
import logging
import sys

import numpy as np
import pandas as pd
from geographiclib.geodesic import Geodesic
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import readDs2Arr

logger = logging.getLogger(__name__)
gdal.UseExceptions()

# define the WGS84 ellipsoid
GEOD = Geodesic.WGS84
RESOLUTION = 0.0001
PROB_LIMIT = 100

COL_CLASS_ID = "class_id"
COL_MASK = "mask"
COL_PROB = "prob"
COL_PROB_VALUES = "prob_values"
COL_SUM = "sum"
COL_CLZ_MASK = "clz_mask"
COL_BND_MASK = "bnd_mask"
COL_STRA_MASK = "stra_mask"
COL_STATE_MASK = "state_mask"
COL_CNTY_MASK = "cnty_mask"


def cal_area_a_pixel(ul_lat, ul_lon, resolution):
    polygon = GEOD.Polygon()
    pts = [
        [ul_lat, ul_lon],
        [ul_lat - resolution, ul_lon],
        [ul_lat - resolution, ul_lon + resolution],
        [ul_lat, ul_lon + resolution]
    ]
    for pt in pts:
        polygon.AddPoint(pt[0], pt[1])

    num, perim, area = polygon.Compute()
    return area


def cal_row_area(row_prob, px_area, all_prob_set, nodata_set=()):
    """ pixel area is only related with longitude when in the same latitude"""
    unique, counts = np.unique(row_prob, return_counts=True)
    cnt_dict = dict(zip(unique, counts))
    # for nodata in nodata_set:
    #     del cnt_dict[nodata]

    ini_keys = cnt_dict.keys()
    for nodata in nodata_set:
        if nodata in ini_keys:
            del cnt_dict[nodata]

    keys = cnt_dict.keys()
    # add missing prob with 0 count
    missing_keys = all_prob_set - set(keys)
    for k in missing_keys:
        cnt_dict[k] = 0

    od = collections.OrderedDict(sorted(cnt_dict.items()))
    row_prob_cnt = np.array(list(od.values()))
    row_area = row_prob_cnt * px_area
    return row_area


def cal_area_in_2d_arr(arr2d, all_prob_set, ulx, uly, yoff=0, resolution=RESOLUTION, nodata_set=None):
    if nodata_set is None:
        nodata_set = [const.UInt8_NoData]
    df = pd.DataFrame(arr2d)
    df_area = pd.DataFrame(columns=all_prob_set)
    logger.info("calculate pixel area for all rows, ulx: %s, uly: %s, yoff: %s, resolution: %s"
                % (ulx, uly, yoff, resolution))
    for index, row in df.iterrows():
        row_prob = df.loc[index]
        pt_ul_lat = uly - resolution * (yoff + index)
        pt_ul_lon = ulx
        # calculate pixel area by upper left lat/lon and resolution
        px_area = cal_area_a_pixel(pt_ul_lat, pt_ul_lon, resolution)
        # summarize pixel areas for all prob values [0, 100]
        row_area = cal_row_area(row_prob, px_area, all_prob_set, nodata_set)
        df_area.loc[index] = row_area

    return df_area


def do(infile, out_csv, resolution=None, prob_limit=None, tile=None, no_data_set=None):
    if resolution is None:
        resolution = RESOLUTION
    if prob_limit is None:
        prob_limit = PROB_LIMIT
    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates(infile)
    ds = gdal.Open(infile)
    width = ds.RasterXSize
    height = ds.RasterYSize
    n_size = width * height

    logger.info("infile: %s, width: %s, height: %s, size: %s" % (infile, width, height, n_size))

    arr2d = readDs2Arr(ds, 1)
    all_prob_set = set(range(0, prob_limit + 1))
    df_area = cal_area_in_2d_arr(arr2d, all_prob_set, ulx, uly, yoff=0, resolution=resolution, nodata_set=no_data_set)

    arr_area_sum = df_area.sum(axis=0).values
    df_out = pd.DataFrame(columns=all_prob_set)
    df_out.loc[0] = arr_area_sum
    df_out['sum'] = np.sum(arr_area_sum)
    df_out.insert(0, 'tile', tile)

    logger.info("write to csv: %s" % out_csv)
    df_out.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.6f')


def add_parser(description="calculate pixel area by probability"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=False,
                        help="pixel resolution in degree, default: 0.0001 degree (roughly 10 m)")
    parser.add_argument("-l",
                        "--prob_limit",
                        type=int,
                        required=False,
                        help="probability limit, default: 100 (for Byte values [0, 100])")
    parser.add_argument("-n",
                        "--no_data_list",
                        type=int,
                        nargs='+',
                        required=False,
                        help="nodata list")
    return parser


def main():
    parser = add_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    out_csv = args.out_csv
    resolution = args.resolution
    prob_limit = args.prob_limit
    no_data_list = args.no_data_list
    if no_data_list is not None:
        no_data_set = set(no_data_list)
    else:
        no_data_set = set(const.UInt8_NoData)
    do(infile, out_csv, resolution, prob_limit, no_data_set)


if __name__ == '__main__':
    try:
        main()
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
