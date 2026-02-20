#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import math

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import Composite
from awards.util import file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0

"""
this is the basic composite with meta outputs.
calculate the meta information (idx, doy) for a composite time window
we can pass any basic composite to here. (Median/NthMax/NthMin)
"""


def process_single_band(sat: Satellite, infiles,
                        comp_outfile,
                        composite: Composite,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False):
    # T51TYN_20190506T022551_B01_60m.tif
    n_files = len(infiles)
    if n_files == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return

    if not with_overwrite and file_util.exists(comp_outfile):
        logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
        return

    img_space = ImgSpace(sat, infiles)

    try:
        _core_do(img_space, comp_outfile, batch_size_in_height, batch_size_in_width, composite,
                 with_overwrite=with_overwrite)
    except Exception as e:
        logger.exception(e)


def _core_do(img_space: ImgSpace,
             comp_out_tif=None,
             batch_size_in_height=None,
             batch_size_in_width=None,
             composite=None,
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
    val_tup_list = composite_in_batch(img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                      n_batch, n_batch_height, n_batch_width, rank_size, composite)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(comp_out_tif):
        logger.warning(f"comp_out_tif exits and skip: {comp_out_tif}")
    else:
        send_obj = (rank, val_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, comp_out_tif,
                                  height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj,
                                  gdal_dtype=info.gdal_dtype,
                                  nodata=info.nodata)  # we always use 0 as no-data for SR/NBAR


def composite_in_batch(img_space: ImgSpace, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                       n_batch, n_batch_height, n_batch_width, rank_cnt,
                       composite, with_invalid=False):
    info = img_space.info
    width = info.width
    height = info.height
    nodata = info.nodata

    df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                 batch_size_in_height, batch_size_in_width,
                                                 n_batch, n_batch_height, n_batch_width, rank_cnt, with_invalid,
                                                 check_dtype=False, tag_str="core_mpi_band_basic_comp")

    res_comp_val_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"_composite_in_batch, rank {rank}/{rank_size}, {batch_idx_in_rank}")
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_composite_in_batch, rank: %s/%s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, rank_size, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))
        # input
        # df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        df_input = df_dict[idx.idx]  # get the df for current batch idx
        ini_rows = len(df_input)

        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # initial index

        # cal median vi and corresponding idx of safes list @see CompositeMetaSafe
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                 nodata=nodata, dtype=info.dtype)

        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

    del df_dict

    return res_comp_val_tup_list
