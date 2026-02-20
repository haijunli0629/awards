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
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common.gdal_func import readDs2Arr1D
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
PREFIX = 'val-'


def do(infile, out_csv, value_limit,
       batch_size_in_height=None,
       batch_size_in_width=None,
       nodata_set=(),
       tile="",
       prefix=PREFIX):
    if value_limit is None:
        value_limit = value_limit
    ds = gdal.Open(infile)
    width = ds.RasterXSize
    height = ds.RasterYSize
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
    all_value_set = set(range(0, value_limit + 1)).union(nodata_set)
    df_out = _batch_calculate(ds, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                              all_value_set, nodata_set, prefix)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_out)
    _gather_and_write(send_obj, ROOT, out_csv, tile)


def _gather_and_write(send_obj, root, out_csv, tile):
    recv_obj = comm.gather(send_obj, root=root)
    if rank == root:
        logger.info("rank %s, _gather_and_write" % rank)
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
        # concatenate arrays
        com_list_df = pd.concat(list_df)
        arr_area_sum = com_list_df.sum(axis=0).values
        df_out = pd.DataFrame(columns=com_list_df.columns)
        df_out.loc[0] = arr_area_sum
        df_out['sum'] = np.sum(arr_area_sum)
        df_out.insert(0, "tile", tile)

        file_util.mkdir_for_file(out_csv)
        logger.info("write to csv: %s" % out_csv)
        df_out.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.3f')


def _build_cnt_df(arr1d, all_value_set, nodata_set=(), prefix=PREFIX):
    from collections import Counter
    counter = Counter(arr1d)
    cnt_dict = dict(counter)

    # ini_keys = cnt_dict.keys()
    # for nodata in nodata_set:
    #     if nodata in ini_keys:
    #         del cnt_dict[nodata]

    keys = cnt_dict.keys()
    missing_keys = all_value_set - set(keys)
    for k in missing_keys:
        cnt_dict[k] = 0

    od = collections.OrderedDict(sorted(cnt_dict.items()))
    row_cnt = np.array(list(od.values()))
    columns = [f"{prefix}{val}" for val in od.keys()]
    df = pd.DataFrame(columns=columns)
    df.loc[0] = row_cnt
    return df


def _batch_calculate(dataset, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                     all_value_set, nodata_set, prefix):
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
        arr1d = readDs2Arr1D(dataset, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        tmp_df = _build_cnt_df(arr1d, all_value_set, nodata_set, prefix=prefix)
        list_df.append(tmp_df)

    df_area = pd.concat(list_df)
    arr_area_sum = df_area.sum(axis=0).values
    df_out = pd.DataFrame(columns=df_area.columns)
    df_out.loc[0] = arr_area_sum
    return df_out


def main():
    parser = argparse.ArgumentParser(description="MPI: get unique count of raster values")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-l",
                        "--value_limit",
                        type=int,
                        required=True,
                        help="value limit")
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
    parser.add_argument("-p",
                        "--prefix",
                        required=False,
                        default=PREFIX,
                        help="prefix of DN values")
    parser.add_argument("-t",
                        "--tile",
                        default="",
                        required=False,
                        help="tile")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    out_csv = args.out_csv
    value_limit = args.value_limit
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    nodata_list = args.nodata_list
    tile = args.tile
    prefix = args.prefix

    if nodata_list is not None:
        nodata_set = set(nodata_list)
    else:
        nodata_set = ()
    do(infile, out_csv, value_limit, batch_size_in_height, batch_size_in_width, nodata_set, tile, prefix)


if __name__ == '__main__':
    try:
        logger.info("mpi_raster_uniq_cnt starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_raster_uniq_cnt all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)