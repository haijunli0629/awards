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
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.agg.core import aggregate
from awards.agg.core.aggregate import COL_MASK, COL_PROB, COL_PROB_SE
from awards.agg.core.param import AggParameters
from awards.common import const
from awards.common.gdal_func import ImgBasicInfo
from awards.rf.model import predict
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(conf,
       is_chunk_mode=predict.IS_CHUNK_MODE,
       memory_limit_mb=predict.MEMORY_LIMIT_MB,
       batch_size_in_height=None,
       batch_size_in_width=None,
       with_overwrite=False):
    params = AggParameters(conf)
    agg_class = params.aggregate_class

    if not with_overwrite:
        # if file_util.exists(agg_class.pred_file) \
        if file_util.exists(agg_class.prob_file) \
                and file_util.exists(agg_class.prob_se_file) \
                and file_util.exists(agg_class.mask_file):
            logger.warning("all outfile exist, skip., agg_class: %s" % agg_class)
            return

    info = ImgBasicInfo(params.reference_tif)
    width = info.width
    height = info.height

    # ==================== cal in all ranks in batch_size_in_height
    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== _batch_aggregate, mpi running ==========
    # return tuple list (idx, xoff, yoff, arr2d), which will be used to write into tif file by blocks
    y_mask_tup_list, y_prob_tup_list, y_prob_se_tup_list = _batch_aggregate(params, info, batch_idx_in_rank,
                                                                            batch_size_in_height, batch_size_in_width,
                                                                            is_chunk_mode,
                                                                            memory_limit_mb)

    out_agg = params.aggregate_class
    # gathers data in root rank, send data as a tuple
    send_obj = (rank, y_mask_tup_list)
    # _gather_and_write_pred(send_obj, ROOT, info, out_agg.mask_file)
    mpi_util.gather_and_write(send_obj, ROOT, out_agg.mask_file, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)

    send_obj = (rank, y_prob_tup_list)
    # _gather_and_write_pred(send_obj, ROOT, info, out_agg.prob_file)
    mpi_util.gather_and_write(send_obj, ROOT, out_agg.prob_file, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)

    send_obj = (rank, y_prob_se_tup_list)
    # _gather_and_write_pred(send_obj, ROOT, info, out_agg.prob_se_file)
    mpi_util.gather_and_write(send_obj, ROOT, out_agg.prob_se_file, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)


def _batch_aggregate(params: AggParameters, img_info: ImgBasicInfo, batch_idx_in_rank, batch_size_in_height,
                     batch_size_in_width,
                     is_chunk_mode, memory_limit_mb):
    t1 = datetime.now()
    logger.info("_batch_aggregate starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = img_info.width
    height = img_info.height
    i = 0
    cnt = len(batch_idx_in_rank)
    # return tuple list (idx, xoff, yoff, arr2d), which will be used to write into tif file by blocks
    y_mask_tup_list = []
    y_prob_tup_list = []
    y_prob_se_tup_list = []
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_batch_aggregate, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))

        input_data = aggregate.read_input_data(params, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        tmp_df_agg = aggregate.aggregate_with_chunk(input_data,
                                                    is_chunk_mode=is_chunk_mode,
                                                    memory_limit_mb=memory_limit_mb)

        tmp_mask_2d = np.reshape(tmp_df_agg[COL_MASK].values, (ysize, xsize))
        y_mask_tup_list.append((idx.idx, xoff, yoff, tmp_mask_2d))

        tmp_prob_2d = np.reshape(tmp_df_agg[COL_PROB].values, (ysize, xsize))
        y_prob_tup_list.append((idx.idx, xoff, yoff, tmp_prob_2d))

        tmp_prob_se_2d = np.reshape(tmp_df_agg[COL_PROB_SE].values, (ysize, xsize))
        y_prob_se_tup_list.append((idx.idx, xoff, yoff, tmp_prob_se_2d))

    running_time = datetime.now() - t1
    logger.info("_batch_aggregate finished, rank: %s, idx_in_rank: %s, running_time: %s" %
                (rank, batch_idx_in_rank, running_time))
    return y_mask_tup_list, y_prob_tup_list, y_prob_se_tup_list


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    parser.add_argument("-c",
                        "--conf_yml",
                        required=True,
                        help="yaml config file which defines input and output classes and files")
    parser.add_argument("--chunk_mode",
                        dest="is_chunk_mode",
                        action='store_true',
                        help="whether to calculate in chunks, default is False")
    parser.add_argument("-memory_limit_mb",
                        "--memory_limit_mb",
                        type=int,
                        required=False,
                        help="single chunk input data memory limit in Mb, should be integer, default is 64 Mb, "
                             "only will be used when is_chunk_mode is True")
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
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    conf = args.conf_yml
    is_chunk_mode = args.is_chunk_mode
    memory_limit_mb = args.memory_limit_mb
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    do(conf, is_chunk_mode, memory_limit_mb,
       batch_size_in_height=batch_size_in_height,
       batch_size_in_width=batch_size_in_width,
       with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_aggregate start...")
        main()
        logger.info("mpi_aggregate done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
