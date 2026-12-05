#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import math
from typing import List

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.strategy import CntComposite, Composite
from awards.util import file_util, mpi_util, nb_util, rf_util
from awards.util.rs_file_util import DirUtil, ImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def process_single_band(sat: Satellite, year, granule_dirs, infiles,
                        in_suffix,
                        outdir, out_prefix, out_bandname,
                        composite: Composite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=True,
                        with_meta=True,
                        out_nodata=const.Zero):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name
    comp_range = range(1, comp_cnt + 1)
    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num > comp_cnt or num <= 0:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "and greater than 0 when using composite rule [%s]" %
                                 (num, nth_of_frequencies, comp_cnt, composite.rule))
        comp_range = nth_of_frequencies
        logger.debug("only composite for nth_of_frequencies: %s" % nth_of_frequencies)

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    ref_file = None
    for i in comp_range:
        outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
        if not with_overwrite:
            if file_util.exists(outfile):
                logger.warning("the target outfile exists, skip. file: %s" % outfile)
                continue

        cur_granules = dir_util.list_by_comp_freq(granule_dirs, comp_freq, year, i)
        cur_files = img_util.list_by_comp_freq(infiles, comp_freq, year, i)

        n_granules = len(cur_granules)
        n_files = len(cur_files)
        if n_granules != n_files:
            logger.error(f"n_granules ({n_granules}) != n_files ({n_files}), out_bandname: {out_bandname}, "
                         f"granules: {cur_granules}, some band files might be missing! ")
            # return
            continue  # continue to process

        if n_files == 0:
            if rank == ROOT:
                if is_first_band:
                    # no files found in specific month for some tiles due to the cloud coverage of 80%
                    logger.warning("no files matched by %s (%s), %s/%s, current outfile will be NODATA file, "
                                   "create flag..." % (comp_name, in_suffix, i, comp_cnt))
                    flag_file = "%s/%s.%02d.%s.%s" % (outdir, out_prefix, i, out_bandname, const.FLAG_NO_SRC)
                    file_util.touch(flag_file)

                if ref_file is None:
                    for interval in comp_range:
                        ref_files = img_util.list_by_comp_freq(infiles, comp_freq, year, interval)
                        if len(ref_files) > 0:
                            ref_file = ref_files[0]
                            break
                if ref_file is None and len(infiles) > 0:
                    ref_file = infiles[0]
                if ref_file is None:
                    raise ValueError("ref_file is none, not a single files found")

                gdal_func.writeNoDataArr2Tif(ref_file, outfile, noData=out_nodata)
                if is_first_band and with_meta:
                    gdal_func.writeNoDataArr2Tif(ref_file, meta_idx_outfile,
                                                 gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData)
            continue

        if rank == ROOT:
            logger.info("files matched by %s (%s), %s/%s: %s, outfile: %s" %
                        (comp_name, in_suffix, i, comp_cnt, n_files, outfile))

        img_space = None
        if rank == ROOT:
            logger.debug("root-op, ImgSpace ini...")
            img_space = ImgSpace(sat, cur_files)
        img_space = comm.bcast(img_space, root=ROOT)

        _core_do(img_space, outfile, meta_idx_outfile, batch_size_in_height, batch_size_in_width,
                 composite, with_meta,
                 out_nodata=out_nodata)

    logger.info("suffix: %s, all tasks done for band (%s)..." % (in_suffix, out_bandname))


def _core_do(img_space: ImgSpace,
             out_tif,
             meta_idx_out_tif=None,
             batch_size_in_height=None,
             batch_size_in_width=None,
             composite: Composite = None,
             with_meta=True,
             out_nodata=const.Zero,
             gdal_dtype=None):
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
    val_tup_list, idx_tup_list = _composite_in_batch(img_space, batch_idx_in_rank,
                                                     batch_size_in_height, batch_size_in_width,
                                                     n_batch, n_batch_height, n_batch_width, rank_size,
                                                     composite, with_meta, out_nodata=out_nodata)

    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    # gathers data in root rank, send data as a tuple
    send_obj = (rank, val_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, out_tif, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj,
                              gdal_dtype=gdal_dtype, nodata=out_nodata)

    if with_meta and len(idx_tup_list) > 0:
        send_obj = (rank, idx_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, meta_idx_out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj,
                                  gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)


def validate_df_input(df_input, invalid_data: List = None):
    logger.debug("df_input all shape: %s" % str(df_input.shape))
    all_rows = len(df_input)
    if invalid_data is not None and len(invalid_data) > 0:
        # df_input = df_input.replace(invalid_data, np.nan)  # remove rows where all cell is invalid
        df_input = nb_util.replace_df(df_input, invalid_data, np.nan)

    df_input = df_input.dropna(how="all")  # remove rows where all cell is NaN

    valid_rows = len(df_input)
    logger.debug("df_input remain shape: %s" % str(df_input.shape))
    logger.debug("df_input masked invalid rows: %s" % (all_rows - valid_rows))
    return df_input


def _composite_in_batch(img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                        n_batch, n_batch_height, n_batch_width, rank_cnt,
                        composite: Composite,
                        with_meta=True,
                        out_nodata=const.Zero):
    info = img_space.info
    width = info.width
    height = info.height
    dtype = info.dtype

    df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                 batch_size_in_height, batch_size_in_width,
                                                 n_batch, n_batch_height, n_batch_width, rank_cnt,
                                                 tag_str="core_mpi_band")
    res_val_tup_list = []
    res_idx_tup_list = []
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
        logger.debug("_composite_in_batch, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))

        # df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        df_input = df_dict[idx.idx]  # get the df for current batch idx
        ini_rows = len(df_input)
        if isinstance(composite, CntComposite):
            # For observation counting, only drop pixels that are raster NoData (e.g. out-of-swath 255)
            # in every scene; observed-but-cloudy pixels (e.g. Cld=1) must stay so CntComposite records
            # 0 valid observations rather than conflating them with out-of-swath NoData.
            drop_nodata = [info.nodata] if info.nodata is not None else composite.invalid_data
            df_input = validate_df_input(df_input, drop_nodata)
        else:
            df_input = validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # input idx for prediction
        # do composite
        tmp_val, tmp_idx = composite.do_composite(df_input, dtype)
        # restore band
        restored_val = rf_util.restore_pred(ini_rows, tmp_val, arr_input_idx, nodata=out_nodata, dtype=dtype)
        tmp_val_2d = np.reshape(restored_val, (ysize, xsize))
        res_val_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d))
        # restore idx
        if with_meta and tmp_idx is not None:
            restored_idx = rf_util.restore_pred(ini_rows, tmp_idx, arr_input_idx, nodata=const.Int16_NoData, dtype=np.int16)
            tmp_idx_2d = np.reshape(restored_idx, (ysize, xsize))
            res_idx_tup_list.append((idx.idx, xoff, yoff, tmp_idx_2d))

    return res_val_tup_list, res_idx_tup_list
