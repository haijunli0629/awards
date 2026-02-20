#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#




import argparse
import logging
import math
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import gdal_func
from awards.common.gdal_func import readDs2Arr
from awards.postprocess.core.cal_prob_area_in_tile import PROB_LIMIT, RESOLUTION, cal_area_in_2d_arr
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(infile, tile, out_csv, prob_limit=None,
       batch_size_in_height=None,
       batch_size_in_width=None,
       with_overwrite=False,
       resolution=None):
    if resolution is None:
        resolution = RESOLUTION
    if prob_limit is None:
        prob_limit = PROB_LIMIT
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning("out_csv (%s) exists, skip." % out_csv)
        return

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
    all_prob_set = set(range(0, prob_limit + 1))
    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates_by_ds(ds)
    df_out = _batch_calculate(ds, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                              all_prob_set, ulx, uly, resolution)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_out)
    _gather_and_write(send_obj, ROOT, out_csv, all_prob_set, tile)


def _gather_and_write(send_obj, root, out_csv, all_prob_set, tile):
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
        # concatenate arrays
        com_list_df = pd.concat(list_df)
        arr_area_sum = com_list_df.sum(axis=0).values
        df_out = pd.DataFrame(columns=all_prob_set)
        df_out.loc[0] = arr_area_sum
        df_out['sum'] = np.sum(arr_area_sum)
        df_out.insert(0, 'tile', tile)

        file_util.mkdir_for_file(out_csv)
        logger.info("write to csv: %s" % out_csv)
        df_out.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.3f')


def _batch_calculate(dataset, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                     all_prob_set, ulx, uly, resolution):
    logger.info("_batch_calculate starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    # ulx, lry, lrx, uly = gdal_func.get_extent_coordinates_by_ds(dataset)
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
        logger.info("rank: %s, %s/%s, cal_area_in_2d_arr_with_mask, ulx: %s, uly: %s, yoff: %s, resolution: %s"
                    % (rank, i, cnt, ulx, uly, yoff, resolution))
        tmp_df_area = cal_area_in_2d_arr(arr2d, all_prob_set, ulx, uly, yoff, resolution)
        list_df.append(tmp_df_area)

    df_area = pd.concat(list_df)
    arr_area_sum = df_area.sum(axis=0).values
    df_out = pd.DataFrame(columns=all_prob_set)
    df_out.loc[0] = arr_area_sum
    # df_out['sum'] = np.sum(arr_area_sum)
    # df_out.insert(0, 'tile', tile)
    return df_out


def main():
    parser = argparse.ArgumentParser(description="MPI: calculate pixel areas by probability for one input file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="tile name, which is used for identification")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-l",
                        "--prob_limit",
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
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=False,
                        help="pixel resolution in degree, default: 0.0001 degree (roughly 10 m)")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    tile = args.tile
    out_csv = args.out_csv
    prob_limit = args.prob_limit
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    resolution = args.resolution

    do(infile, tile, out_csv, prob_limit, batch_size_in_height, batch_size_in_width, with_overwrite, resolution)


if __name__ == '__main__':
    try:
        logger.info("mpi_cal_prob_area_chunk starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cal_prob_area_chunk all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
