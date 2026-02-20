#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging

import numpy as np
from osgeo import gdal

from awards.ard.const import CROP_END_INTV, CROP_START_INTV, DEM_NAMES, LANDSAT_BAND_IDS, VI_NAMES
from awards.common import const, gdal_func
from awards.rf.core.rf_img import LandsatTfMultiDirImgSpace
from awards.util import rf_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def _sample(df_input, width, height, spacing_pix):
    arr_idx = df_input.index
    arr_idx_2d = np.reshape(arr_idx, (height, width))  # reshape array to 2d
    sampled_arr_idx_2d = arr_idx_2d[::spacing_pix, ::spacing_pix]
    sampled_arr_idx_1d = sampled_arr_idx_2d.flatten()
    df_sampled = df_input.loc[sampled_arr_idx_1d]
    return df_sampled


def _do_it(img_space: LandsatTfMultiDirImgSpace, out_csv=None, out_sample_tif=None,
           year=None, with_tif=True, out_nodata=const.Int16_NoData, spacing_pix=10):
    info = img_space.info
    df_input = img_space.read_as_df()
    [rows, cols] = df_input.shape
    width = info.width
    height = info.height
    n_size = info.size
    tile = img_space.tile

    logger.info("width: %s, height: %s, size: %s, df_input rows and cols: %s, %s" %
                (width, height, n_size, rows, cols))

    geos = info.geos
    proj = info.proj
    dataType = gdal.GDT_Byte
    noData = 255

    df_input['idx'] = df_input.index
    df_sampled = _sample(df_input, width, height, spacing_pix)

    retained_cols = ['idx'] + img_space.feats  # the 'idx' is used for calculating row/col idx, not for training
    out_df = rf_util.validate_df_fillnan_with_nodata(df_sampled, retained_cols, fill_nan_value=out_nodata)

    len_out = len(out_df)
    candi = rf.core.basic.COL_CAND
    if candi in out_df.columns:  # if df contain candidate column
        out_df = out_df[out_df[candi] == 1]
        len_out_candi = len(out_df)
        len_out_no_candi = len_out - len_out_candi
        logger.info(f"len_out: {len_out}, len_out_candi: {len_out_candi}, no candi removed: {len_out_no_candi}")

    logger.info("calculate row_idx, col_idx, px_x, px_y")
    idx = np.array(out_df.index.values, dtype=np.int32)
    row_idx = (idx / width).astype(int)
    col_idx = idx - row_idx * width
    px_x, px_y = gdal_func.get_pixel_coordinates_by_geos(geos, col_idx, row_idx)

    # insert column: tile/target/percent
    out_df.insert(0, 'tile', tile)
    out_df.insert(1, 'spacing', spacing_pix)
    out_df.insert(2, 'px_x', px_x)
    out_df.insert(3, 'px_y', px_y)
    # out_df.insert(4, 'idx', idx)
    out_df.insert(4, 'idx_row', row_idx)
    out_df.insert(5, 'idx_col', col_idx)
    out_df.insert(6, 'year', year)
    out_df.insert(7, 'tgt_class', "")

    out_df.loc[out_df[rf.core.basic.COL_TGT] == 0, 'tgt_class'] = "other"
    out_df.loc[out_df[rf.core.basic.COL_TGT] == 1, 'tgt_class'] = "corn"
    out_df.loc[out_df[rf.core.basic.COL_TGT] == 2, 'tgt_class'] = "soy"

    # Allowed values
    valid_values = [0, 1, 2]

    # Check if all values are in the list
    is_valid = out_df[rf.core.basic.COL_TGT].isin(valid_values).all()

    unique, counts = np.unique(out_df[rf.core.basic.COL_TGT], return_counts=True)
    logger.info("out_df arr_sample_tgt counts: %s" % (dict(zip(unique, counts))))
    if not is_valid:
        raise ValueError(f"the unique values of classes should be 3, but actual: {unique}")

    logger.info("write sample tgt to out_csv: %s" % out_csv)
    out_df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.6f')

    if with_tif:
        # arr_tgt_1d = df_input[rf.core.basic.COL_TGT].astype(np.uint8).to_numpy()
        # arr_sample_tgt = arr_tgt_1d
        # mask = np.ones((height * width, ), dtype=bool)  # np.ones_like(a,dtype=bool)
        # arr_final_idx = out_df.index.values
        # mask[~arr_final_idx] = False
        # arr_sample_tgt[mask] = 255  # non-sample pixels as 255

        df_input.set_index('idx', drop=False, inplace=True)
        out_df.set_index('idx', drop=False, inplace=True)

        df_input['sample_tgt'] = 255
        df_input.loc[out_df.index, 'sample_tgt'] = out_df[rf.core.basic.COL_TGT]
        arr_sample_tgt = df_input['sample_tgt']

        unique, counts = np.unique(arr_sample_tgt, return_counts=True)
        logger.info("arr_sample_tgt counts: %s" % (dict(zip(unique, counts))))

        arr_sample_tgt_2d = np.reshape(arr_sample_tgt, (height, width))  # reshape array to 2d
        [rows_2d, cols_2d] = arr_sample_tgt_2d.shape
        logger.info("arr_sample_tgt_2d rows and cols: %s, %s" % (rows_2d, cols_2d))

        logger.info("write sample tgt to tif: %s" % out_sample_tif)
        gdal_func.writeArr2Tif(out_sample_tif, arr_sample_tgt_2d, 1, noData, dataType, geos, proj)

    return out_csv


def do(tile, indir_sr, indir_vi, indir_dem, year, start_intv=CROP_START_INTV, end_intv=CROP_END_INTV,
       band_ids=LANDSAT_BAND_IDS, vi_names=VI_NAMES, dem_names=DEM_NAMES,
       tgt_file=None, candi_file=None, out_csv=None, out_sample_tif=None,
       with_tif=True, out_nodata=const.Int16_NoData, spacing_pix=10):
    indir_dict = {
        rf_util.STR_SR: indir_sr,
        rf_util.STR_VI: indir_vi,
        rf_util.STR_DEM: indir_dem
    }
    rf_img_space = LandsatTfMultiDirImgSpace(tile, indir_dict, year, start_intv, end_intv, band_ids, vi_names,
                                             dem_names, tgt_file, candi_file)
    _do_it(rf_img_space, out_csv, out_sample_tif, year, with_tif, out_nodata, spacing_pix)
    return out_csv
