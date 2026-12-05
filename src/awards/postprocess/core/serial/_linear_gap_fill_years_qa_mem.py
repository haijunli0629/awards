#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import logging
import math
import shutil
from datetime import datetime
from typing import List

import numpy as np

from awards.common.img import CompImg, LinearGapFillImgYearsQaSpace
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)


def do(img_space: LinearGapFillImgYearsQaSpace, out_comp_imgs: List[CompImg],
       batch_size_in_height=None, batch_size_in_width=None, with_overwrite=False):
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

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size=1, rank=0)

    # ============== prediction with standard error, mpi running ==========
    _gap_fill_in_batch(img_space, out_comp_imgs, batch_idx_in_rank,
                       batch_size_in_height, batch_size_in_width, with_overwrite)


def _write_output(img_space: LinearGapFillImgYearsQaSpace, res_tup_list, idx_tup_list, doy_tup_list, qa_tup_list,
                  out_tif, out_meta_idx=None, out_meta_doy=None, out_meta_qa=None, with_overwrite=False):
    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(out_tif):
        logger.warning(f"out_tif exists: {out_tif}")
    else:
        info = img_space.info
        mpi_util.write_tup_list_to_tif(res_tup_list, out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)

    if out_meta_idx is not None:
        if not with_overwrite and file_util.exists(out_meta_idx):
            logger.warning(f"out_meta_idx exists: {out_meta_idx}")
        else:
            info = img_space.meta_idx_info
            mpi_util.write_tup_list_to_tif(idx_tup_list, out_meta_idx, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)

    if out_meta_doy is not None:
        if not with_overwrite and file_util.exists(out_meta_doy):
            logger.warning(f"out_meta_doy exists: {out_meta_doy}")
        else:
            info = img_space.meta_doy_info
            mpi_util.write_tup_list_to_tif(doy_tup_list, out_meta_doy, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)

    if out_meta_qa is not None:
        if not with_overwrite and file_util.exists(out_meta_qa):
            logger.warning(f"out_meta_qa exists: {out_meta_qa}")
        else:
            info = img_space.meta_qa_info
            mpi_util.write_tup_list_to_tif(qa_tup_list, out_meta_qa, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _copy(in_img: CompImg, out_img: CompImg, with_overwrite=False):
    if in_img is None:
        logger.warning(f"input CompImg is None, cannot copy to {out_img.band_file}")
        return
    for src, dst in (
        (in_img.band_file, out_img.band_file),
        (in_img.idx_file, out_img.idx_file),
        (in_img.doy_file, out_img.doy_file),
        (in_img.qa_file, out_img.qa_file),
        (in_img.granule_file, out_img.granule_file),
    ):
        if src is None or dst is None or not file_util.exists(src):
            continue
        if not with_overwrite and file_util.exists(dst):
            logger.warning(f"output file exists, skip copy: {dst}")
            continue
        file_util.mkdir_for_file(dst)
        shutil.copyfile(src, dst)


def _gap_fill_in_batch(img_space: LinearGapFillImgYearsQaSpace, out_comp_imgs: List[CompImg] = None,
                       batch_idx_in_rank=None, batch_size_in_height=None, batch_size_in_width=None,
                       with_overwrite=False):
    t1 = datetime.now()
    width = img_space.info.width
    height = img_space.info.height

    logger.info("_gap_fill_in_batch, idx_in_rank: %s" % (batch_idx_in_rank))

    tgt_comp_intvs = img_space.tgt_comp_intvs
    cnt_tgt = len(tgt_comp_intvs)
    i = 0
    cnt = len(batch_idx_in_rank)
    dict_intv_res = {}
    dict_intv_idx = {}
    dict_intv_doy = {}
    dict_intv_qa = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_composite_in_batch, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))

        # current df of all intervals val/doy/qa/idx images
        # dtype of qa image is Byte, val/doy/idx is Int16, we do not check dtype here
        cur_df_all = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize,
                                          with_file_ids_as_columns=True, check_gdal_dtype=False)

        # cur_df_all = img_space.remove_max_band_vals(cur_df_all)

        cnt_cur = 0
        for tgt_intv in tgt_comp_intvs:
            cnt_cur += 1
            logger.info(f"batch_idx: {i}/{cnt}, do_fill_gap for interval {cnt_cur}/{cnt_tgt}: {tgt_intv}")
            if (tgt_intv <= img_space.min_candi_comp_intv or tgt_intv >= img_space.max_candi_comp_intv):
                logger.warning(f"tgt_comp_intv: ({tgt_intv}), can not apply linear interpolation to the first/last "
                               f"composite within the candi_comp_intvs ({img_space.candi_comp_intvs}), skipping")
                continue

            tmp_res, tmp_meta_idx, tmp_meta_doy, tmp_qa = img_space.do_fill_gap(cur_df_all, tgt_intv)

            intv_str = tgt_intv.to_string()
            res_tup_list = dict_intv_res.get(intv_str, [])
            tmp_val_2d = np.reshape(tmp_res, (ysize, xsize))
            res_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_intv_res = {**dict_intv_res, intv_str: res_tup_list}

            idx_tup_list = dict_intv_idx.get(intv_str, [])
            tmp_val_2d_idx = np.reshape(tmp_meta_idx, (ysize, xsize))
            idx_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d_idx))
            dict_intv_idx = {**dict_intv_idx, intv_str: idx_tup_list}

            doy_tup_list = dict_intv_doy.get(intv_str, [])
            tmp_val_2d_doy = np.reshape(tmp_meta_doy, (ysize, xsize))
            doy_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d_doy))
            dict_intv_doy = {**dict_intv_doy, intv_str: doy_tup_list}

            qa_tup_list = dict_intv_qa.get(intv_str, [])
            tmp_val_2d_qa = np.reshape(tmp_qa, (ysize, xsize))
            qa_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d_qa))
            dict_intv_qa = {**dict_intv_qa, intv_str: qa_tup_list}

    logger.info("write all output images...")
    for out_img in out_comp_imgs:
        intv = out_img.comp_intv
        intv_str = intv.to_string()
        logger.info(f"write all output images, intv: {intv_str}")
        if intv <= img_space.min_candi_comp_intv or intv >= img_space.max_candi_comp_intv:
            logger.info(f"skipped boundary : {intv}, copy from deg directly...")
            in_img = img_space.get_comp_img_by_intv(intv)
            _copy(in_img, out_img, with_overwrite=with_overwrite)
            continue
        res_tup_list = dict_intv_res.get(intv_str)
        if res_tup_list is None:
            logger.warning(f"no gap-filled result for intv {intv_str}, skip writing")
            continue
        idx_tup_list = dict_intv_idx.get(intv_str)
        doy_tup_list = dict_intv_doy.get(intv_str)
        qa_tup_list = dict_intv_qa.get(intv_str)
        out_tif = out_img.band_file
        out_meta_idx = out_img.idx_file
        out_meta_doy = out_img.doy_file
        out_meta_qa = out_img.qa_file
        _write_output(img_space, res_tup_list, idx_tup_list, doy_tup_list, qa_tup_list,
                      out_tif, out_meta_idx, out_meta_doy, out_meta_qa, with_overwrite)
        in_img = img_space.get_comp_img_by_intv(intv)
        if in_img is not None and in_img.granule_file and out_img.granule_file \
                and file_util.exists(in_img.granule_file):
            if with_overwrite or not file_util.exists(out_img.granule_file):
                file_util.mkdir_for_file(out_img.granule_file)
                shutil.copyfile(in_img.granule_file, out_img.granule_file)

    dict_intv_res = None
    dict_intv_idx = None
    dict_intv_doy = None
    dict_intv_qa = None
    running_time = datetime.now() - t1
    logger.info("_gap_fill_in_batch finished, idx_in_rank: %s, running_time: %s" % (batch_idx_in_rank, running_time))
