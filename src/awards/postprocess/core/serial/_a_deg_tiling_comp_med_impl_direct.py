#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import logging
import math
import os
import tempfile

import numpy as np
from osgeo import gdal

from awards.basic_process import geo_proj_shp_ext
from awards.common import const
from awards.common.const import Satellite
from awards.common.img import DegTilingImgSpace, ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import Composite, CompositeFrequency, MedianComposite
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_vi_impl
from awards.util import comp_util, file_util, mpi_util, nb_util, rf_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)

"""
degree tiling by composite implementation
for example: for overlapping pixels from different UTM tiles in a degree tile, we use the median value directly as the 
final composite value
1. clip utm tiles by degree shp, for band and doy images both
2. median composite to retrieve values from utm tiles
"""


def get_band_doy_files(sat: Satellite, base_indir, base_outdir, deg_tile: str, utm_tiles, band, year, nth,
                       composite: Composite, with_overwrite=False, with_individual_meta=False):
    comp_img_util = CompImgUtil(sat)
    # HLS.C30.S23W059.CF_1_Week.2021.16.Nnir.tif
    if sat == Satellite.HLS:
        base_prefix = f"{sat.name}.{const.HLS_C30}"
    else:
        base_prefix = ""
    comp_rule = composite.rule.name
    outdir = f"{base_outdir}/{deg_tile}/{comp_rule}"

    is_skip = False
    band_files = []
    doy_files = []
    qa_files = []

    # ---------- check if out_deg_file all exist
    tile = utm_tiles[0]
    subpath = comp_img_util.build_path(sensor="", year="", tile=tile)
    # s2: ~/data/sentinel-2/chn/2019.med.nir.comp.fill.geo.deg/part-01/N31E104/1m.10m
    # HLS: ~/data/HLS.out/C30/2021/22/K/F/V/CF_1_Week/HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
    indir = f"{base_indir}/{subpath}/{comp_rule}"
    # 51TYN.CF_1_Month.10m.2019.04.B02.tif
    base_with_nth = f"{base_prefix}.T{tile}.{comp_rule}.{year}.{nth:02d}"
    band_file = f"{indir}/{base_with_nth}.{band}.tif"

    filename = file_util.get_filename_in_path(band_file)
    suffix, interval_str, meta_suffix = comp_img_util.parse_comp_interval_suffix(filename)
    basename = f"{base_prefix}.{deg_tile}"
    outfile, meta_idx, meta_doy, meta_granule, meta_qa = CompImgUtil._gen_related_filepaths(outdir, basename, suffix,
                                                                                            with_individual_meta,
                                                                                            with_qa=True)
    if not with_overwrite and file_util.exists(meta_granule) and file_util.exists(meta_idx) \
            and file_util.exists(meta_doy) and file_util.exists(meta_qa) and file_util.exists(outfile):
        logger.warning(f"all meta file found, skip this comp_suffix: {meta_suffix}, outfile: {outfile}")
        is_skip = True
        return is_skip, band_files, doy_files, qa_files, outfile, meta_idx, meta_doy, meta_qa, meta_granule

    for tile in utm_tiles:
        subpath = comp_img_util.build_path(sensor="", year="", tile=tile)
        # s2: ~/data/sentinel-2/chn/2019.med.nir.comp.fill.geo.deg/part-01/N31E104/1m.10m
        # HLS: ~/data/HLS.out/C30/2021/22/K/F/V/CF_1_Week/HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
        indir = f"{base_indir}/{subpath}/{comp_rule}"
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        base_with_nth = f"{base_prefix}.T{tile}.{comp_rule}.{year}.{nth:02d}"
        band_file = f"{indir}/{base_with_nth}.{band}.tif"

        # filename = file_util.get_filename_in_path(band_file)
        # suffix, interval_str, meta_suffix = comp_img_util.parse_comp_interval_suffix(filename)
        # outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(outdir, base_prefix, suffix,
        #                                                                               with_individual_meta)
        # if not with_overwrite and file_util.exists(meta_granule) and file_util.exists(meta_idx) \
        #         and file_util.exists(meta_doy) and file_util.exists(outfile):
        #     logger.warning(f"all meta file found, skip this comp_suffix: {meta_suffix}, outfile: {outfile}")
        #     continue

        if with_individual_meta:
            doy_file = f"{indir}/{base_with_nth}.{const.STR_META_DOY}-{band}.tif"
            qa_file = f"{indir}/{base_with_nth}.{const.STR_META_QA}-{band}.tif"
        else:
            doy_file = f"{indir}/{base_with_nth}.{const.STR_META_DOY}.tif"
            qa_file = f"{indir}/{base_with_nth}.{const.STR_META_QA}.tif"

        band_files.append(band_file)  # current band
        doy_files.append(doy_file)
        qa_files.append(qa_file)
    return is_skip, band_files, doy_files, qa_files, outfile, meta_idx, meta_doy, meta_qa, meta_granule


def do(sat: Satellite, base_indir, base_outdir, deg_tile: str, deg_tile_shp, utm_tiles, band_list, year,
       composite: Composite, resolution, with_overwrite=False, batch_size_in_height=None, batch_size_in_width=None,
       nth_of_frequencies=None, with_individual_meta=False):
    comp_cnt = composite.rule.cnt
    comp_range = range(1, comp_cnt + 1)
    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num > comp_cnt:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "and greater than 0 when using composite rule [%s]" %
                                 (num, nth_of_frequencies, comp_cnt, composite.rule))
        comp_range = nth_of_frequencies
        logger.debug("only composite for nth_of_frequencies: %s" % nth_of_frequencies)

    deg_tile = deg_tile.upper()
    comp_cnt = len(comp_range)
    counter = 0
    for i in comp_range:
        counter += 1
        # -----------------------------------find all candidate for all bands
        for band in band_list:
            logger.info(f"deg tiling for composite interval {counter}/{comp_cnt}, nth: {i}, band: {band}")
            is_skip, band_files, doy_files, qa_files, outfile, meta_idx, meta_doy, meta_qa, meta_granule = \
                get_band_doy_files(sat, base_indir, base_outdir, deg_tile, utm_tiles, band, year, i,
                                   composite, with_overwrite, with_individual_meta)
            if is_skip:
                continue
            do_tiling_with_meta_output(sat, band_files, doy_files, qa_files, deg_tile_shp,
                                       outfile, meta_granule, meta_idx, meta_doy, meta_qa,
                                       composite, resolution, batch_size_in_height, batch_size_in_width, with_overwrite)

def do_tiling_with_meta_output_debug(sat: Satellite, band_files, doy_files, qa_files, tile_shp,
                               outfile, meta_granule, meta_idx, meta_doy, meta_qa,
                               composite: Composite, resolution, batch_size_in_height=None, batch_size_in_width=None,
                               with_overwrite=False):
    file_util.mkdir_for_file(outfile)
    file_util.mkdir_for_file(meta_granule)
    file_util.mkdir_for_file(meta_idx)
    file_util.mkdir_for_file(meta_doy)
    file_util.mkdir_for_file(meta_qa)

    dirname, basename = os.path.split(outfile)
    tmp_dirname = f"{dirname}/_{const.PREFIX_TMP_DIR}"
    file_util.mkdir(tmp_dirname)
    tmp_deg_bands = []
    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
    for infile in band_files:
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % infile)
        tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
        geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
        tmp_deg_bands.append(tmp_deg_outfile)
    logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
    deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

    # reproject doy files
    tmp_deg_doys = []
    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext by shp...")
    for infile in doy_files:
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext infile (%s) by shp..." % infile)
        tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
        geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
        tmp_deg_doys.append(tmp_deg_outfile)
    logger.debug("do_tiling_with_meta_output, mosaic reprojected doy_files: %s" % tmp_deg_doys)
    doy_img_space = ImgSpace(sat, tmp_deg_doys)

    # reproject qa files
    tmp_deg_qas = []
    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext qa_files by shp...")
    for infile in qa_files:
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext infile (%s) by shp..." % infile)
        tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
        geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
        tmp_deg_qas.append(tmp_deg_outfile)
    logger.debug("do_tiling_with_meta_output, mosaic reprojected qa_files: %s" % tmp_deg_qas)
    qa_img_space = ImgSpace(sat, tmp_deg_qas)

    logger.info("do_tiling_with_meta_output, write meta to file: %s" % meta_granule)
    with open(meta_granule, 'w') as file:
        file.write("idx,utm")
        file.write('\n')
        meta_utms = deg_img_space.read_utms_list()
        for meta in meta_utms:
            file.write(repr(meta))
            file.write('\n')

    _core_with_meta_output(deg_img_space, doy_img_space, qa_img_space,
                           outfile, meta_idx, meta_doy, meta_qa,
                           batch_size_in_height, batch_size_in_width, composite, with_overwrite)


def do_tiling_with_meta_output(sat: Satellite, band_files, doy_files, qa_files, tile_shp,
                               outfile, meta_granule, meta_idx, meta_doy, meta_qa,
                               composite: Composite, resolution, batch_size_in_height=None, batch_size_in_width=None,
                               with_overwrite=False):
    file_util.mkdir_for_file(outfile)
    file_util.mkdir_for_file(meta_granule)
    file_util.mkdir_for_file(meta_idx)
    file_util.mkdir_for_file(meta_doy)
    file_util.mkdir_for_file(meta_qa)

    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_deg_bands = []
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
        for infile in band_files:
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % infile)
            tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
            tmp_deg_bands.append(tmp_deg_outfile)
        logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
        deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

        # reproject doy files
        tmp_deg_doys = []
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext by shp...")
        for infile in doy_files:
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext infile (%s) by shp..." % infile)
            tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
            tmp_deg_doys.append(tmp_deg_outfile)
        logger.debug("do_tiling_with_meta_output, mosaic reprojected doy_files: %s" % tmp_deg_doys)
        doy_img_space = ImgSpace(sat, tmp_deg_doys)

        # reproject qa files
        tmp_deg_qas = []
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext qa_files by shp...")
        for infile in qa_files:
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext infile (%s) by shp..." % infile)
            tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
            tmp_deg_qas.append(tmp_deg_outfile)
        logger.debug("do_tiling_with_meta_output, mosaic reprojected qa_files: %s" % tmp_deg_qas)
        qa_img_space = ImgSpace(sat, tmp_deg_qas)

        logger.info("do_tiling_with_meta_output, write meta to file: %s" % meta_granule)
        with open(meta_granule, 'w') as file:
            file.write("idx,utm")
            file.write('\n')
            meta_utms = deg_img_space.read_utms_list()
            for meta in meta_utms:
                file.write(repr(meta))
                file.write('\n')

        _core_with_meta_output(deg_img_space, doy_img_space, qa_img_space,
                               outfile, meta_idx, meta_doy, meta_qa,
                               batch_size_in_height, batch_size_in_width, composite, with_overwrite)


def _core_with_meta_output(deg_img_space: DegTilingImgSpace, doy_img_space: ImgSpace, qa_img_space: ImgSpace,
                           outfile, meta_idx_outfile, meta_doy_outfile, meta_qa_outfile,
                           batch_size_in_height=None, batch_size_in_width=None, composite=None, with_overwrite=False):
    # ==================== read basic info, prepare for mpi running
    info = deg_img_space.info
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
    val_tup_list, idx_tup_list, doy_tup_list, qa_tup_list = _comp_batch(deg_img_space, doy_img_space, qa_img_space,
                                                                        batch_idx_in_rank, batch_size_in_height,
                                                                        batch_size_in_width, composite)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(meta_idx_outfile):
        logger.warning(f"meta_idx_outfile exits and skip: {meta_idx_outfile}")
    else:
        mpi_util.write_tup_list_to_tif(idx_tup_list, meta_idx_outfile, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                       nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(meta_doy_outfile):
        logger.warning(f"meta_doy_outfile exits and skip: {meta_doy_outfile}")
    else:
        mpi_util.write_tup_list_to_tif(doy_tup_list, meta_doy_outfile, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                       nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(meta_qa_outfile):
        logger.warning(f"meta_qa_outfile exits and skip: {meta_qa_outfile}")
    else:
        mpi_util.write_tup_list_to_tif(qa_tup_list, meta_qa_outfile, height=info.height, width=info.width,
                                       geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte,
                                       nodata=const.UInt8_NoData)

    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"comp_out_tif exits and skip: {outfile}")
    else:
        mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width, geos=info.geos,
                                       proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _comp_batch(deg_img_space: DegTilingImgSpace, doy_img_space: ImgSpace, qa_img_space: ImgSpace,
                batch_idx_in_rank, batch_size_in_height, batch_size_in_width, composite):
    info = deg_img_space.info
    width = info.width
    height = info.height
    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    res_comp_doy_tup_list = []
    res_comp_qa_tup_list = []  # composite metadata of qa
    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("_composite_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        logger.info("read deg_img_space...")
        df_input = deg_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ini_rows = len(df_input)
        # validate to float64 with NaN for invalid_data BEFORE QA masking so mask_by_qa never narrows NaN into int16
        df_input_valid = _mpi_band.validate_df_input(df_input, composite.invalid_data)

        # mask df_input with QA layer
        logger.info("read qa_img_space...")
        df_qa = qa_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        df_qa_valid = df_qa.iloc[df_input_valid.index]
        df_input_msked = nb_util.mask_by_qa_df(df=df_input_valid, df_qa=df_qa_valid)
        df_input_msked_valid = _mpi_band.validate_df_input(df_input_msked, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input_msked_valid.index
        df_input_qa = df_qa.iloc[arr_input_idx]

        # composite and get column idx for each pixel
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input_msked_valid, dtype=info.dtype)
        tmp_comp_qa = nb_util.retrieve_val_by_col_idx(a_band=df_input_qa.to_numpy(), a_idx=tmp_comp_idx)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, info.nodata, info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

        # restore idx
        restored_comp_idx = rf_util.restore_pred(ini_rows, tmp_comp_idx, arr_input_idx, const.Int16_NoData, np.int16)
        tmp_comp_idx_2d = np.reshape(restored_comp_idx, (ysize, xsize))
        res_comp_idx_tup_list.append((idx.idx, xoff, yoff, tmp_comp_idx_2d))

        # restore qa
        qa_info = qa_img_space.info
        restored_comp_qa = rf_util.restore_pred(ini_rows, tmp_comp_qa, arr_input_idx, qa_info.nodata, qa_info.dtype)
        tmp_comp_qa_2d = np.reshape(restored_comp_qa, (ysize, xsize))
        res_comp_qa_tup_list.append((idx.idx, xoff, yoff, tmp_comp_qa_2d))

        # retrieve DOY from idx
        df_doy = doy_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        utm_idx_list = df_doy.columns.values  # the utm idx list is the same as the columns of df_doy [0, 1, ...]
        df_doy['utm_idx'] = restored_comp_idx  # composite utm idx
        df_doy['doy'] = const.Int16_NoData  # initial composite doys as nodata
        for utm_idx in utm_idx_list:  # get corresponding utm doy according to the utm idx
            df_doy.loc[df_doy['utm_idx'] == utm_idx, 'doy'] = df_doy.loc[df_doy['utm_idx'] == utm_idx, utm_idx]
        tmp_comp_doy = df_doy['doy'].values
        tmp_comp_doy_2d = np.reshape(tmp_comp_doy, (ysize, xsize))
        res_comp_doy_tup_list.append((idx.idx, xoff, yoff, tmp_comp_doy_2d))

    return res_comp_val_tup_list, res_comp_idx_tup_list, res_comp_doy_tup_list, res_comp_qa_tup_list


def do_parallel(sat, year, csv_file, base_indir, base_outdir, comp_rule, deg_tile, band_list, indir_shps, resolution,
                nodata=None, nth_of_frequencies=None, with_overwrite=False,
                batch_size_in_height=None, batch_size_in_width=None, with_individual_meta=False):
    tile_dict = _mpi_a_deg_tiling_comp_vi_impl.gen_tile_dict(csv_file)
    deg_tile = deg_tile.upper()
    utm_tiles = tile_dict[deg_tile]

    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    if sat == Satellite.S2:
        comp_freq = comp_util.get_composite_frequency_by_str(comp_rule.split('.')[0])  # 1m.10m
    elif sat == Satellite.HLS or sat == Satellite.L8:
        comp_freq = CompositeFrequency(comp_rule)  # CF_1_Week
    else:
        raise ValueError(f"unknown sat: {sat}")
    composite = MedianComposite(comp_freq, invalid_data=nodata)
    do(sat, base_indir, base_outdir, deg_tile, deg_tile_shp, utm_tiles, band_list, year,
       composite, resolution, with_overwrite, batch_size_in_height, batch_size_in_width, nth_of_frequencies, with_individual_meta)
