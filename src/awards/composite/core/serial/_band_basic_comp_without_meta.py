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
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import CntComposite, Composite, SumComposite
from awards.util import comp_util, file_util, mpi_util, rf_util
from awards.util.rs_file_util import DirUtil, ImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

"""
this is the basic composite without meta outputs.
this could be used for CntComposite for All.obs and Valid.obs stats
"""


def process_single_band(sat: Satellite, year, granule_dirs, infiles,
                        in_suffix,
                        outdir, out_prefix, out_bandname,
                        composite: Composite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_skip_no_files_comp=False,
                        replace_nodata_with_zero=False):
    # T51TYN_20190506T022551_B01_60m.tif
    if len(infiles) == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    ref_file = None
    for i in comp_range:
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        if not with_overwrite and file_util.exists(comp_outfile):
            logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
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
            if with_skip_no_files_comp:
                # no files found in specific month for some tiles due to the cloud coverage of 80%
                logger.warning("no files matched by %s (%s), %s/%s, skip." % (comp_name, in_suffix, i, comp_cnt))
            else:
                if is_first_band:
                    # no files found in specific month for some tiles due to the cloud coverage of 80%
                    logger.warning("no files matched by %s (%s), %s/%s, create flag..." %
                                   (comp_name, in_suffix, i, comp_cnt))
                    flag_file = "%s/%s.%02d.%s.%s" % (outdir, out_prefix, i, out_bandname, const.FLAG_NO_SRC)
                    if not file_util.exists(flag_file):
                        file_util.touch(flag_file)

                # create an empty image with all pixels of NoData
                # find a reference file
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

                logger.warning(f"write empty comp_outfile: {comp_outfile}")
                if isinstance(composite, (CntComposite, SumComposite)):
                    out_gd = gdal.GDT_Int16
                    out_nd = const.Zero if replace_nodata_with_zero else const.Int16_NoData
                    gdal_func.writeConstValArr2Tif(ref_file, comp_outfile, gdal_dtype=out_gd,
                                                   const_val=(const.Zero if replace_nodata_with_zero else out_nd),
                                                   noData=const.Int16_NoData)
                else:
                    gdal_func.writeNoDataArr2Tif(ref_file, comp_outfile)
            continue

        logger.info("files matched by %s (%s), %s/%s: %s, comp_outfile: %s" %
                    (comp_name, in_suffix, i, comp_cnt, n_files, comp_outfile))
        img_space = ImgSpace(sat, cur_files)
        _core_do(img_space, comp_outfile, batch_size_in_height, batch_size_in_width, composite, with_overwrite,
                 replace_nodata_with_zero)

    logger.info("suffix: %s, all tasks done for out_bandname (%s)..." % (in_suffix, out_bandname))


def _core_do(img_space: ImgSpace, comp_out_tif=None, batch_size_in_height=None, batch_size_in_width=None,
             composite=None, with_overwrite=False, replace_nodata_with_zero=False):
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

    rank_size = 1
    rank = 0
    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    is_cnt = isinstance(composite, (CntComposite, SumComposite))
    out_gdal_dtype = gdal.GDT_Int16 if is_cnt else info.gdal_dtype
    out_nodata = const.Int16_NoData if is_cnt else info.nodata

    # ============== prediction with standard error, mpi running ==========
    val_tup_list = composite_in_batch(img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                      composite, replace_nodata_with_zero=replace_nodata_with_zero)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(comp_out_tif):
        logger.warning(f"comp_out_tif exits and skip: {comp_out_tif}")
    else:
        mpi_util.write_tup_list_to_tif(val_tup_list, comp_out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=out_gdal_dtype,
                                       nodata=out_nodata)


def composite_in_batch(img_space: ImgSpace, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                       composite, with_invalid=False, replace_nodata_with_zero=False):
    info = img_space.info
    width = info.width
    height = info.height
    is_cnt = isinstance(composite, (CntComposite, SumComposite))
    out_dtype = np.int16 if is_cnt else info.dtype
    nodata = const.Int16_NoData if is_cnt else info.nodata

    res_comp_val_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"_composite_in_batch, {batch_idx_in_rank}")
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_composite_in_batch, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_input)

        if isinstance(composite, CntComposite):
            drop_nodata = [info.nodata] if info.nodata is not None else composite.invalid_data
            df_input = _mpi_band.validate_df_input(df_input, drop_nodata)
        else:
            df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # initial index

        # cal median vi and corresponding idx of safes list @see CompositeMetaSafe
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input, dtype=out_dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, nodata=nodata, dtype=out_dtype)

        if replace_nodata_with_zero:
            restored_comp_val[restored_comp_val == nodata] = const.Zero

        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

    return res_comp_val_tup_list
