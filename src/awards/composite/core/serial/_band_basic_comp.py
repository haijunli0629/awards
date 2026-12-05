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
from awards.composite.core.strategy import Composite
from awards.util import comp_util, file_util, mpi_util, nb_util, rf_util
from awards.util.rs_file_util import DirUtil, ImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()


"""
this is the basic composite with meta outputs.
calculate the meta information (idx, doy) for a composite time window
we can pass any basic composite to here. (Median/NthMax/NthMin)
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
                        with_individual_meta=True,
                        qafiles=None):
    # T51TYN_20190506T022551_B01_60m.tif
    if len(infiles) == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return
    with_qa = qafiles is not None and len(qafiles) > 0
    if qafiles is not None and len(qafiles) == 0:
        logger.error(f"empty qafiles provided, infiles: {infiles}, qafiles: {qafiles}")
        return

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    for i in comp_range:
        if with_individual_meta:
            # for simple median composite, we need to record the meta list for each band
            meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
            meta_qa_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_QA}-{out_bandname}.tif"
            meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
            meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
            meta_qa_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_QA)
            meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        if not with_overwrite and file_util.exists(comp_outfile) and file_util.exists(meta_idx_outfile) \
                and file_util.exists(meta_doy_outfile) and file_util.exists(meta_granule_outfile) \
                and (not with_qa or file_util.exists(meta_qa_outfile)):
            logger.warning(f"already processed, meta_idx_outfile: {meta_idx_outfile}, skip.")
            continue

        cur_granules = dir_util.list_by_comp_freq(granule_dirs, comp_freq, year, i)
        cur_files = img_util.list_by_comp_freq(infiles, comp_freq, year, i)

        n_granules = len(cur_granules)
        n_files = len(cur_files)
        if n_granules != n_files:
            logger.error(f"n_granules ({n_granules}) != n_files ({n_files}), out_bandname: {out_bandname}, "
                         f"some band files might be missing! cur_granules: {cur_granules}, cur_files: {cur_files}")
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
                # if ref_file is None:
                #     for interval in comp_range:
                #         ref_files = img_util.list_by_comp_freq(infiles, comp_freq, year, interval)
                #         if len(ref_files) > 0:
                #             ref_file = ref_files[0]
                #             break
                # if ref_file is None:
                #     raise ValueError(f"ref_file is none, not a single file found for composite ({composite}) in "
                #                      f"{year}, comp_range: {comp_range}")
#
                # if ref_qafile is None:
                #     for interval in comp_range:
                #         ref_qafiles = img_util.list_by_comp_freq(qafiles, comp_freq, year, interval)
                #         if len(ref_qafiles) > 0:
                #             ref_qafile = ref_qafiles[0]
                #             break
                # if ref_qafile is None:
                #     raise ValueError(f"ref_qafile is none, not a single qa file found for composite ({composite}) in "
                #                      f"{year}, comp_range: {comp_range}")

                ref_file = infiles[0]
                if is_first_band or with_individual_meta:
                    logger.warning("write empty meta files (idx/doy/qa/granules_csv)...")
                    gdal_func.writeNoDataArr2Tif(ref_file, meta_idx_outfile, gdal.GDT_Int16, const.Int16_NoData)
                    gdal_func.writeNoDataArr2Tif(ref_file, meta_doy_outfile, gdal.GDT_Int16, const.Int16_NoData)
                    if with_qa:
                        ref_qafile = qafiles[0]
                        gdal_func.writeNoDataArr2Tif(ref_qafile, meta_qa_outfile, gdal.GDT_Byte, const.UInt8_NoData)
                    file_util.mkdir_for_file(meta_granule_outfile)
                    with open(meta_granule_outfile, 'w') as file:
                        file.write("idx,granule_id,doy")
                        file.write('\n')
                logger.warning(f"write empty comp_outfile: {comp_outfile}")
                gdal_func.writeNoDataArr2Tif(ref_file, comp_outfile)
            continue

        qa_img_space = None
        if with_qa:
            cur_qafiles = img_util.list_by_comp_freq(qafiles, comp_freq, year, i)
            n_qafiles = len(cur_qafiles)
            if n_granules != n_qafiles:
                logger.error(f"n_granules ({n_granules}) != n_qafiles ({n_qafiles}), out_bandname: {out_bandname}, "
                             f"granules: {cur_granules}, some qa files might be missing! ")
                # return
                continue  # continue to process
            qa_img_space = ImgSpace(sat, cur_qafiles)

        logger.info("files matched by %s (%s), %s/%s: %s, meta_idx_outfile: %s, comp_outfile: %s" %
                    (comp_name, in_suffix, i, comp_cnt, n_files, meta_idx_outfile, comp_outfile))
        img_space = ImgSpace(sat, cur_files)

        idx_doy_dict = {}
        meta_granules = img_space.read_granules_list()
        for meta in meta_granules:
            idx_doy_dict[meta.idx] = meta.doy

        if not with_overwrite and file_util.exists(meta_granule_outfile):
            logger.warning(f"meta_granule_outfile exits and skip: {meta_granule_outfile}")
        else:
            logger.info("write meta to file: %s" % meta_granule_outfile)
            file_util.mkdir_for_file(meta_granule_outfile)
            with open(meta_granule_outfile, 'w') as file:
                file.write("idx,granule_id,doy")
                file.write('\n')
                for meta in meta_granules:
                    file.write(repr(meta))
                    file.write('\n')

        _core_do(img_space, meta_idx_outfile, meta_doy_outfile, comp_outfile, batch_size_in_height, batch_size_in_width,
                 composite, idx_doy_dict, with_overwrite=with_overwrite,
                 qa_img_space=qa_img_space, meta_qa_out_tif=meta_qa_outfile if with_qa else None)

    logger.info("suffix: %s, all tasks done for out_bandname (%s)..." % (in_suffix, out_bandname))


def _core_do(img_space: ImgSpace, meta_idx_out_tif=None, meta_doy_out_tif=None, comp_out_tif=None,
             batch_size_in_height=None, batch_size_in_width=None, composite=None, idx_doy_dict=None,
             with_overwrite=False, qa_img_space=None, meta_qa_out_tif=None):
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
    val_tup_list, idx_tup_list, doy_tup_list, qa_tup_list = composite_in_batch(img_space, batch_idx_in_rank,
                                                                               batch_size_in_height,
                                                                               batch_size_in_width,
                                                                               composite, idx_doy_dict,
                                                                               qa_img_space=qa_img_space)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(meta_idx_out_tif):
        logger.warning(f"meta_idx_out_tif exits and skip: {meta_idx_out_tif}")
    else:
        mpi_util.write_tup_list_to_tif(idx_tup_list, meta_idx_out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                       nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(meta_doy_out_tif):
        logger.warning(f"meta_doy_out_tif exits and skip: {meta_doy_out_tif}")
    else:
        mpi_util.write_tup_list_to_tif(doy_tup_list, meta_doy_out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                       nodata=const.Int16_NoData)

    if meta_qa_out_tif is not None and qa_img_space is not None:
        if not with_overwrite and file_util.exists(meta_qa_out_tif):
            logger.warning(f"meta_qa_out_tif exits and skip: {meta_qa_out_tif}")
        else:
            mpi_util.write_tup_list_to_tif(qa_tup_list, meta_qa_out_tif, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte,
                                           nodata=const.UInt8_NoData)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(comp_out_tif):
        logger.warning(f"comp_out_tif exits and skip: {comp_out_tif}")
    else:
        mpi_util.write_tup_list_to_tif(val_tup_list, comp_out_tif, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype,
                                       nodata=info.nodata)


def composite_in_batch(img_space: ImgSpace, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                       composite, idx_doy_dict=None, with_invalid=False, qa_img_space: ImgSpace = None):
    info = img_space.info
    width = info.width
    height = info.height
    nodata = info.nodata

    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    res_comp_doy_tup_list = []  # composite metadata of doy
    res_comp_qa_tup_list = []  # composite metadata of qa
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
        logger.info("read input band...")
        df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_input)

        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan

        if qa_img_space is not None:
            # mask df_input with QA layer
            logger.info("read input qa...")
            df_qa = qa_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
            df_input_qa = df_qa.iloc[df_input.index]
            df_input_msked = nb_util.mask_by_qa_df(df=df_input, df_qa=df_input_qa)

            # NOTE: mask out all Nan again. After applying "mask_by_qa", there might be some rows with all NaN, this is
            #   caused by the cases in which QA (derived from Fmask layer) is clear/ha while the band value is Nan. These
            #   cases have been confirmed in
            #     HLS.L30.T10UCV.2021243T191337.v2.0.B04
            #   corresponding composite:
            #     HLS.C30.T10UCV.CF_1_Week.2021.35.Red.tif
            # if we don't remove this all-nan rows, median-composite will throw exceptions "All-NaN slice encountered"
            df_input_msked = _mpi_band.validate_df_input(df_input_msked, composite.invalid_data)  # remove rows with all Nan
            df_input_qa_msked = df_qa.iloc[df_input_msked.index]
        else:
            df_input_msked = df_input
            df_input_qa_msked = None
        arr_input_idx = df_input_msked.index  # initial index

        # composite and get column idx for each pixel
        logger.info("composite numba")
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input_msked, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, nodata=nodata, dtype=info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

        # restore idx
        restored_comp_idx = rf_util.restore_pred(ini_rows, tmp_comp_idx, arr_input_idx, const.Int16_NoData, np.int16)
        tmp_comp_idx_2d = np.reshape(restored_comp_idx, (ysize, xsize))
        res_comp_idx_tup_list.append((idx.idx, xoff, yoff, tmp_comp_idx_2d))

        # restore qa
        if qa_img_space is not None:
            tmp_comp_qa = nb_util.retrieve_val_by_col_idx(a_band=df_input_qa_msked.to_numpy(), a_idx=tmp_comp_idx)
            restored_comp_qa = rf_util.restore_pred(ini_rows, tmp_comp_qa, arr_input_idx,
                                                    const.UInt8_NoData, np.uint8)
            tmp_comp_qa_2d = np.reshape(restored_comp_qa, (ysize, xsize))
            res_comp_qa_tup_list.append((idx.idx, xoff, yoff, tmp_comp_qa_2d))

        # retrieve doy from idx (compare against immutable restored_comp_idx to avoid cascading overwrites)
        if idx_doy_dict is not None:
            arr_doy = np.full_like(restored_comp_idx, const.Int16_NoData)
            for gran_idx, doy in idx_doy_dict.items():
                arr_doy = np.where(restored_comp_idx == gran_idx, doy, arr_doy)
            tmp_comp_doy_2d = np.reshape(arr_doy, (ysize, xsize))
            res_comp_doy_tup_list.append((idx.idx, xoff, yoff, tmp_comp_doy_2d))

    return res_comp_val_tup_list, res_comp_idx_tup_list, res_comp_doy_tup_list, res_comp_qa_tup_list
