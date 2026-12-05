#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import itertools
import logging
import math

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.basic_process import validate_tiff
from awards.common import const, gdal_func
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import Composite
from awards.util import comp_util, file_util, mpi_util, rf_util
from awards.util.rs_file_util import DirUtil, ImgUtil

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


def list_all_candidate_granules(sat: Satellite, year, granule_dirs, composite: Composite, nth_of_frequencies):
    dir_util = DirUtil(sat)
    comp_freq = composite.freq

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    all_granules = []
    for i in comp_range:
        cur_granules = dir_util.list_by_comp_freq(granule_dirs, comp_freq, year, i)
        all_granules.append(cur_granules)
    res = list(itertools.chain.from_iterable(all_granules))
    return res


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
                        with_individual_meta=True):
    # T51TYN_20190506T022551_B01_60m.tif
    if len(infiles) == 0:
        raise ValueError(f"no input files, infiles: {infiles}")

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    ref_file = None
    for i in comp_range:
        if with_individual_meta:
            # for simple median composite, we need to record the meta list for each band
            meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
            meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
            meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
            meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        if not with_overwrite and file_util.exists(comp_outfile) \
                and file_util.exists(meta_idx_outfile) \
                and file_util.exists(meta_doy_outfile) \
                and file_util.exists(meta_granule_outfile):
            logger.warning(f"already processed, meta_idx_outfile: {meta_idx_outfile}, skip.")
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
                if rank == ROOT:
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
                    if ref_file is None:
                        raise ValueError("ref_file is none, not a single files found")

                    if is_first_band:
                        logger.warning("write empty meta files (idx/doy/granules_csv)...")
                        g_dtype = gdal.GDT_Int16
                        nodata = const.Int16_NoData
                        gdal_func.writeNoDataArr2Tif(ref_file, meta_idx_outfile, gdal_dtype=g_dtype, noData=nodata)
                        gdal_func.writeNoDataArr2Tif(ref_file, meta_doy_outfile, gdal_dtype=g_dtype, noData=nodata)
                        with open(meta_granule_outfile, 'w') as file:
                            file.write("idx,granule_id,doy")
                            file.write('\n')
                        logger.warning(f"write empty comp_outfile: {comp_outfile}")
                        gdal_func.writeNoDataArr2Tif(ref_file, comp_outfile)
            continue

        if rank == ROOT:
            logger.info("files matched by %s (%s), %s/%s: %s, meta_idx_outfile: %s, comp_outfile: %s" %
                        (comp_name, in_suffix, i, comp_cnt, n_files, meta_idx_outfile, comp_outfile))

        idx_doy_dict = {}
        img_space = None
        meta_granules = None

        if rank == ROOT:
            logger.debug("root-op, ini ImgSpace, read_granules_list...")
            img_space = ImgSpace(sat, cur_files)
            meta_granules = img_space.read_granules_list()
            for meta in meta_granules:
                idx_doy_dict[meta.idx] = meta.doy

        img_space = comm.bcast(img_space, root=ROOT)
        idx_doy_dict = comm.bcast(idx_doy_dict, root=ROOT)
        meta_granules = comm.bcast(meta_granules, root=ROOT)

        if rank == ROOT:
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

        _core_do(img_space, meta_idx_outfile, meta_doy_outfile, comp_outfile,
                 batch_size_in_height, batch_size_in_width,
                 composite, idx_doy_dict, with_overwrite=with_overwrite)


def validate_comp_single_band(sat: Satellite, year, granule_dirs, infiles,
                        in_suffix,
                        outdir, out_prefix, out_bandname,
                        composite: Composite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_skip_no_files_comp=False,
                        with_individual_meta=True):
    # T51TYN_20190506T022551_B01_60m.tif
    if len(infiles) == 0:
        raise ValueError(f"no input files, infiles: {infiles}")

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    ref_file = None
    for i in comp_range:
        if with_individual_meta:
            # for simple median composite, we need to record the meta list for each band
            meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
            meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
            meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
            meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        if not with_overwrite and file_util.exists(comp_outfile) \
                and file_util.exists(meta_idx_outfile) \
                and file_util.exists(meta_doy_outfile) \
                and file_util.exists(meta_granule_outfile):
            logger.warning(f"already processed, meta_idx_outfile: {meta_idx_outfile}, skip.")
            continue

        cur_granules = dir_util.list_by_comp_freq(granule_dirs, comp_freq, year, i)


    invalid = False
    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    for i in comp_range:
        if with_individual_meta:
            # for simple median composite, we need to record the meta list for each band
            meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
            # meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
            meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
            # meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)

        if not validate_tiff.do(meta_idx_outfile):
            logger.error(f"invalid file found and removed: {meta_idx_outfile}")
            file_util.rmdir(meta_idx_outfile)
            invalid = True

        if not validate_tiff.do(meta_doy_outfile):
            logger.error(f"invalid file found and removed: {meta_doy_outfile}")
            file_util.rmdir(meta_doy_outfile)
            invalid = True

        if not validate_tiff.do(comp_outfile):
            logger.error(f"invalid file found and removed: {comp_outfile}")
            file_util.rmdir(comp_outfile)
            invalid = True
    return invalid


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
                        with_individual_meta=True):
    # T51TYN_20190506T022551_B01_60m.tif
    if len(infiles) == 0:
        raise ValueError(f"no input files, infiles: {infiles}")

    img_util = ImgUtil(sat)
    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_name = composite.rule.name

    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)
    ref_file = None
    for i in comp_range:
        if with_individual_meta:
            # for simple median composite, we need to record the meta list for each band
            meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
            meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
            meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
        else:
            meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
            meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
            meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
        comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)
        if not with_overwrite and file_util.exists(comp_outfile) \
                and file_util.exists(meta_idx_outfile) \
                and file_util.exists(meta_doy_outfile) \
                and file_util.exists(meta_granule_outfile):
            logger.warning(f"already processed, meta_idx_outfile: {meta_idx_outfile}, skip.")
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
                if rank == ROOT:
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
                    if ref_file is None:
                        raise ValueError("ref_file is none, not a single files found")

                    if is_first_band:
                        logger.warning("write empty meta files (idx/doy/granules_csv)...")
                        g_dtype = gdal.GDT_Int16
                        nodata = const.Int16_NoData
                        gdal_func.writeNoDataArr2Tif(ref_file, meta_idx_outfile, gdal_dtype=g_dtype, noData=nodata)
                        gdal_func.writeNoDataArr2Tif(ref_file, meta_doy_outfile, gdal_dtype=g_dtype, noData=nodata)
                        with open(meta_granule_outfile, 'w') as file:
                            file.write("idx,granule_id,doy")
                            file.write('\n')
                        logger.warning(f"write empty comp_outfile: {comp_outfile}")
                        gdal_func.writeNoDataArr2Tif(ref_file, comp_outfile)
            continue

        if rank == ROOT:
            logger.info("files matched by %s (%s), %s/%s: %s, meta_idx_outfile: %s, comp_outfile: %s" %
                        (comp_name, in_suffix, i, comp_cnt, n_files, meta_idx_outfile, comp_outfile))

        idx_doy_dict = {}
        img_space = None
        meta_granules = None

        if rank == ROOT:
            logger.debug("root-op, ini ImgSpace, read_granules_list...")
            img_space = ImgSpace(sat, cur_files)
            meta_granules = img_space.read_granules_list()
            for meta in meta_granules:
                idx_doy_dict[meta.idx] = meta.doy

        img_space = comm.bcast(img_space, root=ROOT)
        idx_doy_dict = comm.bcast(idx_doy_dict, root=ROOT)
        meta_granules = comm.bcast(meta_granules, root=ROOT)

        if rank == ROOT:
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

        _core_do(img_space, meta_idx_outfile, meta_doy_outfile, comp_outfile,
                 batch_size_in_height, batch_size_in_width,
                 composite, idx_doy_dict, with_overwrite=with_overwrite)

    logger.info("suffix: %s, all tasks done for out_bandname (%s)..." % (in_suffix, out_bandname))


def _core_do(img_space: ImgSpace,
             meta_idx_out_tif=None,
             meta_doy_out_tif=None,
             comp_out_tif=None,
             batch_size_in_height=None,
             batch_size_in_width=None,
             composite=None,
             idx_doy_dict=None,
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
    val_tup_list, idx_tup_list, doy_tup_list = composite_in_batch(img_space, batch_idx_in_rank,
                                                                  batch_size_in_height,
                                                                  batch_size_in_width,
                                                                  n_batch, n_batch_height,
                                                                  n_batch_width, rank_size,
                                                                  composite,
                                                                  idx_doy_dict)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(meta_idx_out_tif):
        logger.warning(f"meta_idx_out_tif exits and skip: {meta_idx_out_tif}")
    else:
        send_obj = (rank, idx_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, meta_idx_out_tif, height=info.height,
                                  width=info.width,
                                  geos=info.geos, proj=info.proj,
                                  gdal_dtype=gdal.GDT_Int16,
                                  nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(meta_doy_out_tif):
        logger.warning(f"meta_doy_out_tif exits and skip: {meta_doy_out_tif}")
    else:
        send_obj = (rank, doy_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, meta_doy_out_tif, height=info.height,
                                  width=info.width,
                                  geos=info.geos, proj=info.proj,
                                  gdal_dtype=gdal.GDT_Int16,
                                  nodata=const.Int16_NoData)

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
                       composite, idx_doy_dict=None, with_invalid=False):
    info = img_space.info
    width = info.width
    height = info.height
    nodata = info.nodata

    df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                 batch_size_in_height, batch_size_in_width,
                                                 n_batch, n_batch_height, n_batch_width, rank_cnt, with_invalid,
                                                 check_dtype=False, tag_str="core_mpi_band_basic_comp")

    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    res_comp_doy_tup_list = []  # composite metadata of doy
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

        # restore idx
        restored_comp_idx = rf_util.restore_pred(ini_rows, tmp_comp_idx, arr_input_idx,
                                                 nodata=const.Int16_NoData, dtype=np.int16)
        tmp_comp_idx_2d = np.reshape(restored_comp_idx, (ysize, xsize))
        res_comp_idx_tup_list.append((idx.idx, xoff, yoff, tmp_comp_idx_2d))

        # retrieve doy from idx (compare against immutable restored_comp_idx to avoid cascading overwrites)
        if idx_doy_dict is not None:
            arr_doy = np.full_like(restored_comp_idx, const.Int16_NoData)
            for gran_idx, doy in idx_doy_dict.items():
                arr_doy = np.where(restored_comp_idx == gran_idx, doy, arr_doy)
            tmp_comp_doy_2d = np.reshape(arr_doy, (ysize, xsize))
            res_comp_doy_tup_list.append((idx.idx, xoff, yoff, tmp_comp_doy_2d))

    del df_dict

    return res_comp_val_tup_list, res_comp_idx_tup_list, res_comp_doy_tup_list
