#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
# import __init__ to add py scripts root dir into system path
import logging

import numpy as np
import pandas as pd
from numpy.random import RandomState
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.const import COL_TGT, RANDOM_STATE
from awards.ml.rf.core.rf_img import RfMetMultiDirImgSpace
from awards.util import rf_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def _sample(tile, df_input, n_size, pct):
    cnt_pt = int(n_size * float(pct))
    len_input = len(df_input)
    if cnt_pt >= len_input:
        logger.warning(f"tile: {tile}, cnt_pt ({cnt_pt}) >= len_input ({len(df_input)}) all input will be sampled")
        df_random = df_input
    else:
        # repetitive random
        df_input = df_input.reset_index(drop=True)  # reset index as incremental sequences
        rng = RandomState(RANDOM_STATE)
        arr_random_idx = rng.choice(len_input, size=cnt_pt, replace=False)
        df_random = df_input.loc[arr_random_idx]
    return df_random


def _do_it(img_space: RfMetMultiDirImgSpace,
           pos_pct, neg_pct, out_csv=None, out_sample_tif=None,
           year=None, tgt_class=None, with_tif=False, out_nodata=const.Int16_NoData, tgt_code=1):
    info = img_space.info
    df_input = img_space.read_as_df()
    [rows, cols] = df_input.shape
    width = info.width
    height = info.height
    n_size = info.size
    tile = img_space.tile

    logger.info("width: %s, height: %s, size: %s, df_input rows and cols: %s, %s" % (width, height, n_size, rows, cols))

    geos = info.geos
    proj = info.proj
    dataType = gdal.GDT_Byte
    noData = 255

    df_input['idx'] = df_input.index
    df_input_pos = df_input[df_input[COL_TGT] == tgt_code]  # positive class, target
    df_input_neg = df_input[df_input[COL_TGT] != tgt_code]  # negative class, non-target

    df_random_pos = _sample(tile, df_input_pos, n_size, pos_pct)
    df_random_neg = _sample(tile, df_input_neg, n_size, neg_pct)
    df = pd.concat([df_random_pos, df_random_neg], axis=0)

    retained_cols = ['idx'] + img_space.train_feats  # the 'idx' is used for calculating row/col idx, not for training
    out_df = rf_util.validate_df_fillnan_with_nodata(df, retained_cols, fill_nan_value=out_nodata)

    logger.info("calculate row_idx, col_idx, px_x, px_y")
    # Use the preserved original flat pixel index ('idx') rather than reset DataFrame index
    idx = np.array(out_df['idx'].values, dtype=np.int64)
    row_idx = (idx // width).astype(np.int64)
    col_idx = (idx - row_idx * width).astype(np.int64)
    px_x, px_y = gdal_func.get_pixel_coordinates_by_geos(geos, col_idx, row_idx)

    # insert column: tile/target/percent
    out_df.insert(0, 'tile', tile)
    out_df.insert(1, 'positive_percent', pos_pct)
    out_df.insert(2, 'negative_percent', neg_pct)
    out_df.insert(3, 'px_x', px_x)
    out_df.insert(4, 'px_y', px_y)
    # out_df.insert(5, 'idx', idx)
    out_df.insert(5, 'idx_row', row_idx)
    out_df.insert(6, 'idx_col', col_idx)
    out_df.insert(7, 'year', year)
    out_df.insert(8, 'tgt_class', tgt_class)

    # out_df.loc[out_df[rf.core.basic.COL_TGT] != 0, rf.core.basic.COL_TGT] = tgt_code
    # the output sample is always binary
    # e.g., if soybean (code = 2) is the target, the output code is coverted to 1
    out_df.loc[out_df[COL_TGT] != tgt_code, COL_TGT] = 0  # non-target as 0
    out_df.loc[out_df[COL_TGT] == tgt_code, COL_TGT] = 1  # target as 1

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
        df_input.loc[out_df.index, 'sample_tgt'] = out_df[COL_TGT]
        arr_sample_tgt = df_input['sample_tgt']

        unique, counts = np.unique(arr_sample_tgt, return_counts=True)
        logger.info("arr_sample_tgt counts: %s" % (dict(zip(unique, counts))))

        arr_sample_tgt_2d = np.reshape(arr_sample_tgt, (height, width))  # reshape array to 2d
        [rows_2d, cols_2d] = arr_sample_tgt_2d.shape
        logger.info("arr_sample_tgt_2d rows and cols: %s, %s" % (rows_2d, cols_2d))

        logger.info("write sample tgt to tif: %s" % out_sample_tif)
        gdal_func.writeArr2Tif(out_sample_tif, arr_sample_tgt_2d, 1, noData, dataType, geos, proj)

    return out_csv


def do(tile, indir_met, conf, tgt_file, pos_pct, neg_pct, out_csv, out_sample_tif,
       year=None, tgt_class=None, with_tif=False, out_nodata=const.Int16_NoData, tgt_code=1, with_exact_met=False):
    indir_dict = {
        rf_util.STR_MET: indir_met,
    }
    rf_img_space = RfMetMultiDirImgSpace(tile, indir_dict, conf, tgt_file, with_dem=False,
                                         with_exact_met=with_exact_met)
    _do_it(rf_img_space, pos_pct, neg_pct, out_csv, out_sample_tif, year, tgt_class, with_tif, out_nodata, tgt_code)
    return out_csv
