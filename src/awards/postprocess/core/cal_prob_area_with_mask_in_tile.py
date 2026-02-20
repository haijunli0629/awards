#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#

import collections
import logging
import sys

import numpy as np
import pandas as pd
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import readDs2Arr, readFile2Arr
from awards.postprocess.core.cal_prob_area_in_tile import (
    COL_MASK,
    COL_PROB,
    COL_PROB_VALUES,
    PROB_LIMIT,
    RESOLUTION,
    add_parser,
    cal_area_a_pixel,
)
from awards.util import file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def cal_row_area_with_mask(row_prob, row_mask, px_area, all_prob_set, nodata_set=()):
    """ calculate prob area in a single row with mask categories
        return a dataframe containing mask values and corresponding prob areas
        mask | 0    | 1    | ... | 100  |
        A    | 1.22 | 3.01 | ... | 45.3 |
        F    | 1.22 | 3.01 | ... | 45.3 |
    """
    # build df with mask column and corresponding prob column
    df = pd.DataFrame()
    df[COL_MASK] = row_mask
    df[COL_PROB] = row_prob

    # group columns into list by mask value
    # https://stackoverflow.com/questions/22219004/how-to-group-dataframe-rows-into-list-in-pandas-groupby
    df_group = df.groupby(COL_MASK)[COL_PROB].apply(list).reset_index(name=COL_PROB_VALUES)

    # out df with column (mask, prob_set)
    out_df_row_stat = pd.DataFrame(columns=[COL_MASK] + list(all_prob_set))
    for index, row in df_group.iterrows():
        mask = df_group.loc[index][COL_MASK]
        prob_values = df_group.loc[index][COL_PROB_VALUES]
        unique, counts = np.unique(prob_values, return_counts=True)
        cnt_dict = dict(zip(unique, counts))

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
        a_row = [mask] + list(row_area)
        out_df_row_stat.loc[index] = a_row

    return out_df_row_stat


def cal_area_in_2d_arr_with_mask(arr2d, arr2d_mask, all_prob_set, ulx, uly, yoff=0, resolution=RESOLUTION,
                                 nodata_set=None):
    if nodata_set is None:
        nodata_set = [const.UInt8_NoData]
    df = pd.DataFrame(arr2d)
    df_mask = pd.DataFrame(arr2d_mask)

    # for each row, there will be a dataframe containing all mask categories
    # and their corresponding prob area statistics
    df_row_area_list = []
    for index, row in df.iterrows():
        row_prob = df.loc[index]
        row_mask = df_mask.loc[index]
        pt_ul_lat = uly - resolution * (yoff + index)
        pt_ul_lon = ulx
        # calculate pixel area by upper left lat/lon and resolution
        px_area = cal_area_a_pixel(pt_ul_lat, pt_ul_lon, resolution)
        # summarize pixel areas for all prob values [0, 100]
        tmp_df_row_area = cal_row_area_with_mask(row_prob, row_mask, px_area, all_prob_set, nodata_set)
        df_row_area_list.append(tmp_df_row_area)

    # merge dataframes and summarize column values
    # https://stackoverflow.com/questions/23361218/pandas-dataframe-merge-summing-column
    df_final_area = pd.concat(df_row_area_list).groupby([COL_MASK]).sum().reset_index()

    return df_final_area


def do(infile, maskfile, out_csv, resolution=None, prob_limit=None, tile=None, no_data_set=None, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(out_csv):
            logger.warning("out_csv (%s) exists, skip." % out_csv)
            return
    if resolution is None:
        resolution = RESOLUTION
    if prob_limit is None:
        prob_limit = PROB_LIMIT
    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates(infile)
    ds = gdal.Open(infile)
    width = ds.RasterXSize
    height = ds.RasterYSize
    n_size = width * height

    logger.info("infile: %s, maskfile: %s, width: %s, height: %s, size: %s" % (infile, maskfile, width, height, n_size))

    arr2d = readDs2Arr(ds, 1)
    all_prob_set = set(range(0, prob_limit + 1))

    arr2d_mask = readFile2Arr(maskfile, 1)
    df_area = cal_area_in_2d_arr_with_mask(arr2d, arr2d_mask, all_prob_set, ulx, uly, yoff=0, resolution=resolution,
                                           nodata_set=no_data_set)

    # arr_area_sum = df_area.sum(axis=0).values
    # df_out = pd.DataFrame(columns=all_prob_set)
    # df_out.loc[0] = arr_area_sum
    # df_out['sum'] = np.sum(arr_area_sum)
    # df_out.insert(0, 'tile', tile)

    logger.info("write to csv: %s" % out_csv)
    df_area.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.6f')
    return df_area


def main():
    parser = add_parser(description="calculate pixel area by probability with mask")
    parser.add_argument("-m",
                        "--mask",
                        required=True,
                        help="input file of mask")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    mask = args.mask
    out_csv = args.out_csv
    resolution = args.resolution
    prob_limit = args.prob_limit
    no_data_list = args.no_data_list
    if no_data_list is not None:
        no_data_set = set(no_data_list)
    else:
        no_data_set = set(const.UInt8_NoData)
    do(infile, mask, out_csv, resolution, prob_limit, no_data_set)


if __name__ == '__main__':
    try:
        main()
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
