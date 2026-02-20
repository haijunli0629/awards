#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import collections
import logging
import math
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common.gdal_func import readDs2Arr
from awards.postprocess.core.cal_prob_area_in_tile import COL_MASK, COL_SUM
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
COL_VALUE = "value"
COL_VALUE_LIST = "value_list"


def do(infile, mask, out_csv, value_limit=None,
       batch_size_in_height=None,
       batch_size_in_width=None,
       nodata_set=()):
    if value_limit is None:
        value_limit = value_limit

    ds = gdal.Open(infile)
    width = ds.RasterXSize
    height = ds.RasterYSize

    ds_mask = gdal.Open(mask)
    width_mask = ds_mask.RasterXSize
    height_mask = ds_mask.RasterYSize

    if width != width_mask or height != height_mask:
        raise ValueError("infile (%s, %s) and mask (%s, %s) have different width/height!" %
                         (width, height, width_mask, height_mask))

    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    all_value_set = set(range(0, value_limit + 1))
    df_out = _batch_calculate(ds, ds_mask, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                              all_value_set, nodata_set)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_out)
    _gather_and_write(send_obj, ROOT, out_csv)


def _gather_and_write(send_obj, root, out_csv):
    recv_obj = comm.gather(send_obj, root=root)
    if rank == root:
        logger.info("rank %s, _gather_and_write_pred" % rank)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple_list = []
        for a_tup in recv_obj:
            tuple_list.append(a_tup)
            count += 1

        if count != rank_size:
            logger.error("count (%s) != n_chunks (%s)" % (count, rank_size))
        # sort by rank
        tuple_list.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple_list]
        list_df = [i[1] for i in tuple_list]
        logger.debug("com_rank_list: %s" % rank_list)
        df_out = pd.concat(list_df).groupby([COL_MASK]).sum().reset_index()
        file_util.mkdir_for_file(out_csv)
        logger.info("write to csv: %s" % out_csv)
        df_out.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.3f')


def _row_uniq_cnt_with_mask(row_val, row_mask, all_value_set, nodata_set=()):
    """ calculate prob area in a single row with mask categories
        return a dataframe containing mask values and corresponding prob areas
        mask | 0    | 1    | ... | 100  |
        A    | 1.22 | 3.01 | ... | 45.3 |
        F    | 1.22 | 3.01 | ... | 45.3 |
    """
    # build df with mask column and corresponding prob column
    df = pd.DataFrame()
    df[COL_MASK] = row_mask
    df[COL_VALUE] = row_val

    # group columns into list by mask value
    # https://stackoverflow.com/questions/22219004/how-to-group-dataframe-rows-into-list-in-pandas-groupby
    df_group = df.groupby(COL_MASK)[COL_VALUE].apply(list).reset_index(name=COL_VALUE_LIST)

    # out df with column (mask, prob_set)
    out_df_row_stat = pd.DataFrame(columns=[COL_MASK] + list(all_value_set))
    for index, row in df_group.iterrows():
        mask = df_group.loc[index][COL_MASK]
        values = df_group.loc[index][COL_VALUE_LIST]
        counter = Counter(values)
        cnt_dict = dict(counter)

        ini_keys = cnt_dict.keys()
        for nodata in nodata_set:
            if nodata in ini_keys:
                del cnt_dict[nodata]

        keys = cnt_dict.keys()
        # add missing prob with 0 count
        missing_keys = all_value_set - set(keys)
        for k in missing_keys:
            cnt_dict[k] = 0

        od = collections.OrderedDict(sorted(cnt_dict.items()))
        row_cnt = np.array(list(od.values()))
        a_row = [mask] + list(row_cnt)
        out_df_row_stat.loc[index] = a_row

    return out_df_row_stat


def _build_cnt_df_with_mask(arr2d, arr2d_mask, all_value_set, nodata_set=()):
    df = pd.DataFrame(arr2d)
    df_mask = pd.DataFrame(arr2d_mask)

    # for each row, there will be a dataframe containing all mask categories
    # and their corresponding prob area statistics
    df_row_list = []
    for index, row in df.iterrows():
        row_prob = df.loc[index]
        row_mask = df_mask.loc[index]
        tmp_df_row = _row_uniq_cnt_with_mask(row_prob, row_mask, all_value_set, nodata_set)
        df_row_list.append(tmp_df_row)

    # merge dataframes and summarize column values
    # https://stackoverflow.com/questions/23361218/pandas-dataframe-merge-summing-column
    df_final_area = pd.concat(df_row_list).groupby([COL_MASK]).sum().reset_index()

    return df_final_area


def _batch_calculate(dataset, dataset_mask, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                     all_value_set, nodata_set=()):
    logger.info("_batch_calculate starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    i = 0
    cnt = len(batch_idx_in_rank)
    list_df = []
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_batch_calculate, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))
        arr2d = readDs2Arr(dataset, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        arr2d_mask = readDs2Arr(dataset_mask, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        tmp_df = _build_cnt_df_with_mask(arr2d, arr2d_mask, all_value_set, nodata_set)
        list_df.append(tmp_df)

    # merge dataframes and summarize column values
    df_res = pd.concat(list_df).groupby([COL_MASK]).sum().reset_index()
    arr_sum = df_res.sum(axis=1).values
    df_res[COL_SUM] = arr_sum
    return df_res


def main():
    parser = argparse.ArgumentParser(description="MPI: get unique count of raster values with mask file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-m",
                        "--mask",
                        required=True,
                        help="mask tif file")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-l",
                        "--value_limit",
                        type=int,
                        required=False,
                        help="probability limit, default: 100 (for Byte values [0, 100])")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height, a MPI process for each batch")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    parser.add_argument("-n",
                        "--nodata_list",
                        type=int,
                        nargs='+',
                        required=False,
                        help="nodata list for input file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    mask = args.mask
    out_csv = args.out_csv
    value_limit = args.value_limit
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    nodata_list = args.nodata_list

    if nodata_list is not None:
        no_data_set = set(nodata_list)
    else:
        no_data_set = ()
    do(infile, mask, out_csv, value_limit, batch_size_in_height, batch_size_in_width, no_data_set)


if __name__ == '__main__':
    try:
        logger.info("mpi_raster_uniq_cnt_with_mask starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_raster_uniq_cnt_with_mask all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
