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
import pandas as pd

# to add py scripts root dir into system path
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.strategy import MetaComposite
from awards.util import comp_util, file_util, mpi_util
from awards.util.rs_file_util import DirUtil, ImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

"""
this is the second composite according to existing meta idx image during a composite time window
we can pass any complex composite (MetaComposite) to here as long as we have the corresponding meta idx. 

    such as MedianVI/MaxVI/NthMaxVI

we could retrieve band values according to the meta idx
"""


def process_single_band(sat: Satellite, year, granule_dirs, infiles,
                        in_suffix,
                        outdir, out_prefix, out_bandname,
                        composite: MetaComposite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_invalid=False,
                        with_skip_no_files_comp=False):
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
    for i in comp_range:
        meta_idx_file = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
        meta_granules_file = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)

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

        ref_file = None
        if n_files == 0:
            if with_skip_no_files_comp:
                # no files found in specific month for some tiles due to the cloud coverage of 80%
                logger.warning("no files matched by %s (%s), %s/%s, skip." % (comp_name, in_suffix, i, comp_cnt))
            else:
                if is_first_band:
                    # no files found in specific month for some tiles due to the cloud coverage of 80%
                    logger.warning("no files matched by %s (%s), %s/%s, create flag if not exists..." %
                                   (comp_name, in_suffix, i, comp_cnt))
                    flag_file = "%s/%s.%02d.%s.%s" % (outdir, out_prefix, i, out_bandname, const.FLAG_NO_SRC)
                    if not file_util.exists(flag_file):
                        file_util.touch(flag_file)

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

                logger.warning(f"write empty outfile: {outfile}")
                gdal_func.writeNoDataArr2Tif(ref_file, outfile)
            continue

        logger.info("files matched by %s (%s), %s/%s: %s, outfile: %s, meta_idx_file: %s" %
                    (comp_name, in_suffix, i, comp_cnt, n_files, outfile, meta_idx_file))

        df_meta_granules = pd.read_csv(meta_granules_file)
        df_meta_granules.columns = df_meta_granules.columns.str.replace(' ', '')  # remove whitespaces in column names
        cnt_candidate = len(df_meta_granules)

        # TODO: we can not get compositing red-edge and thermal bands both if we use the median NNIR as the rule
        #   because whether the median NNIR is derived from S3O or L30, there would be red-edge or thermal bands that
        #   are missing in the other sensor. For example, if the median-NNIR id derived from S30, we could get the
        #   compositing red-edge bands based on the MetaIdx, but we could not get the thermal bands from the MetaIdx
        #   since there is no thermal bands for S30. (so, the simple median value composite might be a better option??)
        if n_files != cnt_candidate:
            raise ValueError("n_files (%s) is not equal to cnt_candidate (%s) "
                             "by composite [%s]" % (n_files, cnt_candidate, composite))

        img_space = ImgSpace(sat, cur_files)
        _core_do(img_space, outfile, meta_idx_file, batch_size_in_height, batch_size_in_width,
                 composite, with_overwrite, with_invalid)

    logger.info("suffix: %s, all tasks done for band (%s)..." % (in_suffix, out_bandname))


def _core_do(img_space: ImgSpace,
             out_tif,
             meta_idx_file=None,
             batch_size_in_height=None,
             batch_size_in_width=None,
             composite=None,
             with_overwrite=False,
             with_invalid=False):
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

    # ============== prediction with standard error, mpi running ==========
    comp_val_tup_list = _composite_in_batch(img_space, meta_idx_file,
                                            batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                            composite, with_invalid)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(out_tif):
        logger.warning(f"out_tif exits and skip: {out_tif}")
    else:
        mpi_util.write_tup_list_to_tif(comp_val_tup_list, out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj,
                                       gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _composite_in_batch(img_space, meta_idx_file,
                        batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                        composite: MetaComposite, with_invalid=False):
    width = img_space.info.width
    height = img_space.info.height
    dtype = img_space.info.dtype
    nodata = img_space.info.nodata

    res_val_tup_list = []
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
        # read meta idx
        arr_meta_idx = gdal_func.readFile2Arr1d(meta_idx_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)

        # do composite via meta idx
        tmp_val = composite.do_composite_via_meta_idx(df_input, arr_meta_idx,
                                                      meta_idx_nodata=const.Int16_NoData,
                                                      dtype=dtype, nodata=nodata)
        # reshape to 2-d
        tmp_val_2d = np.reshape(tmp_val, (ysize, xsize))
        res_val_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d))

    return res_val_tup_list
