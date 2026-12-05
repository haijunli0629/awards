#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging
import math
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common.img import LinearGapFillImgSpace
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def do(img_space: LinearGapFillImgSpace,
       tgt_interval, df_dict,
       out_tif,
       batch_size_in_height=None,
       batch_size_in_width=None,
       out_meta_idx=None,
       out_meta_doy=None,
       with_overwrite=False):
    # ==================== read basic info, prepare for mpi running
    info = img_space.info
    if batch_size_in_height is None:
        batch_size_in_height = info.height
    if batch_size_in_width is None:
        batch_size_in_width = info.width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(info.height / batch_size_in_height)
    n_batch_width = math.ceil(info.width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    res_tup_list, idx_tup_list, doy_tup_list = _gap_fill_in_batch(img_space, batch_idx_in_rank,
                                                                  batch_size_in_height, batch_size_in_width,
                                                                  tgt_interval, df_dict)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(out_tif):
        logger.debug(f"not gather and write, out_tif exists: {out_tif}")
    else:
        send_obj = (rank, res_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj,
                                  gdal_dtype=info.gdal_dtype, nodata=info.nodata)

    if out_meta_idx is not None:
        if not with_overwrite and file_util.exists(out_meta_idx):
            logger.debug(f"not gather and write, out_meta_idx exists: {out_meta_idx}")
        else:
            idx_info = img_space.meta_idx_info
            send_obj = (rank, idx_tup_list)
            mpi_util.gather_and_write(send_obj, ROOT, out_meta_idx, height=idx_info.height, width=idx_info.width,
                                      geos=idx_info.geos, proj=idx_info.proj,
                                      gdal_dtype=idx_info.gdal_dtype, nodata=idx_info.nodata)

    if out_meta_doy is not None:
        if not with_overwrite and file_util.exists(out_meta_doy):
            logger.debug(f"not gather and write, out_meta_doy exists: {out_meta_doy}")
        else:
            doy_info = img_space.meta_doy_info
            send_obj = (rank, doy_tup_list)
            mpi_util.gather_and_write(send_obj, ROOT, out_meta_doy, height=doy_info.height, width=doy_info.width,
                                      geos=doy_info.geos, proj=doy_info.proj,
                                      gdal_dtype=doy_info.gdal_dtype, nodata=doy_info.nodata)


def _gap_fill_in_batch(img_space: LinearGapFillImgSpace,
                       batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                       tgt_interval, df_dict):
    t1 = datetime.now()
    width = img_space.info.width
    height = img_space.info.height

    logger.info("_gap_fill_in_batch, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    res_tup_list = []
    meta_idx_tup_list = []
    meta_doy_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_composite_in_batch, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))

        cur_df_all = df_dict[idx.idx]  # current df of all intervals val/doy/idx images

        # tmp_res, tmp_meta_idx, tmp_meta_doy = img_space.do_fill_gap_bak(cur_df_all, tgt_interval)
        tmp_res, tmp_meta_idx, tmp_meta_doy = img_space.do_fill_gap(cur_df_all, tgt_interval)

        tmp_val_2d = np.reshape(tmp_res, (ysize, xsize))
        res_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d))

        tmp_val_2d_idx = np.reshape(tmp_meta_idx, (ysize, xsize))
        meta_idx_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d_idx))

        tmp_val_2d_doy = np.reshape(tmp_meta_doy, (ysize, xsize))
        meta_doy_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d_doy))

    running_time = datetime.now() - t1
    logger.debug("_gap_fill_in_batch finished, rank: %s, idx_in_rank: %s, running_time: %s" %
                 (rank, batch_idx_in_rank, running_time))
    return res_tup_list, meta_idx_tup_list, meta_doy_tup_list
