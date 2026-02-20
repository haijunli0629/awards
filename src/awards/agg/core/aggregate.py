#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from osgeo import gdal

from awards.agg.core.param import AggParameters, AggregateInputData, RfAggregateImg
from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()
IN_NODATA = 0
OUT_NODATA = 255
IS_CHUNK_MODE = False
BATCH_SIZE_IN_HEIGHT = 1000
# only be used with chunk_mode, 14 mins for 1km mosaic tile
MEMORY_LIMIT_MB = 64
_1MB = 1024 * 1024
_1GB = 1024 * _1MB
PROB_THRESHOLD = 0.5

COL_ID = 'id'
COL_MASK = 'mask'
COL_PRED = 'pred'
COL_PROB = 'prob'
COL_PROB_SE = 'prob_se'
COL_SUM = 'sum'


def _retrieve_and_set_agg_values(tgt_idxes, tgt_ids, all_ids, df_prob, df_prob_se, df_agg):
    """ retrieve corresponding pred/prob/prob.se by index and ids, from initial df of pred/prob/prob.se,
        so, we have to determine the index and final class ids before use this method.
     """
    nodata = const.Float32_NoData
    # tmp df to find idx, and corresponding prob/prob.se
    df_tmp_idx = pd.DataFrame(index=tgt_idxes)
    df_tmp_idx[COL_MASK] = tgt_ids  # final class is the tgt_ids
    df_tmp_idx[COL_PROB] = nodata  # corresponding prob
    df_tmp_idx[COL_PROB_SE] = nodata  # corresponding prob
    for a_id in all_ids:
        tmp_idx = df_tmp_idx[df_tmp_idx[COL_MASK] == a_id].index
        # find corresponding prob/prob.se
        df_tmp_idx.loc[tmp_idx, COL_PROB] = df_prob.loc[tmp_idx, a_id]
        df_tmp_idx.loc[tmp_idx, COL_PROB_SE] = df_prob_se.loc[tmp_idx, a_id]

    df_agg.loc[tgt_idxes, COL_MASK] = df_tmp_idx[COL_MASK]
    df_agg.loc[tgt_idxes, COL_PROB] = df_tmp_idx[COL_PROB]
    df_agg.loc[tgt_idxes, COL_PROB_SE] = df_tmp_idx[COL_PROB_SE]
    return df_agg


def agg_from_mask(input_data: AggregateInputData):
    ids = input_data.ids
    df_mask = input_data.df_mask
    df_prob = input_data.df_prob
    df_prob_se = input_data.df_prob_se

    df_agg = df_mask.copy()
    df_agg[COL_PROB] = np.nan
    df_agg[COL_PROB_SE] = np.nan

    for clz_id in ids:
        idx_id = df_mask[df_mask[COL_MASK] == clz_id].index
        df_agg.loc[idx_id, COL_PROB] = df_prob.loc[idx_id, clz_id]
        df_agg.loc[idx_id, COL_PROB_SE] = df_prob_se.loc[idx_id, clz_id]

    return df_agg


def core_do_aggregation(input_data: AggregateInputData):
    ids = input_data.ids
    df_prob = input_data.df_prob
    df_prob_se = input_data.df_prob_se

    # --------- sort and find the top 2 maximum values
    df_prob_sort = pd.DataFrame(np.sort(df_prob.values))
    df_prob_nlargest = pd.DataFrame()
    df_prob_nlargest["1"] = df_prob_sort.iloc[:, -1]  # max
    df_prob_nlargest["2"] = df_prob_sort.iloc[:, -2]  # 2nd max

    df_prob_nlargest_equal = df_prob_nlargest[df_prob_nlargest["1"] == df_prob_nlargest["2"]]  # max == 2nd max
    df_prob_nlargest_not_equal = df_prob_nlargest[df_prob_nlargest["1"] != df_prob_nlargest["2"]]  # max != 2nd max

    prob_equal_idx = df_prob_nlargest_equal.index
    prob_not_equal_idx = df_prob_nlargest_not_equal.index

    # inital agg df
    df_agg = pd.DataFrame(index=df_prob.index)
    size = len(df_agg)
    nodata = const.UInt8_NoData
    nodata_arr = np.empty(size, dtype=np.uint8)
    nodata_arr.fill(nodata)

    nodata_float = const.Float32_NoData
    nodata_arr_float = np.empty(size, dtype=np.float32)
    nodata_arr_float.fill(nodata_float)

    df_agg[COL_MASK] = nodata_arr
    df_agg[COL_PROB] = nodata_float
    df_agg[COL_PROB_SE] = nodata_float

    # -------- for pixels, not equal prob, find max prob
    df_prob_not_equal = df_prob.loc[prob_not_equal_idx]
    prob_not_equal_idxmax = df_prob_not_equal.idxmax(axis=1)
    prob_not_equal_values = prob_not_equal_idxmax.values  # the corresponding column name are the final class
    df_agg = _retrieve_and_set_agg_values(prob_not_equal_idx, prob_not_equal_values, ids,
                                          df_prob, df_prob_se, df_agg)

    # -------- for mix pixels, but equal prob, find min prob.se
    # https://stackoverflow.com/questions/53169397/pandas-keep-only-top-n-values-and-set-others-to-0
    df_prob_equal = df_prob.loc[prob_equal_idx]
    # generate the nlargest mask, if the cell value is in nlargest (top 2), the mask cell is True
    df_mask = df_prob_equal.rank(axis=1, method='min', ascending=False) <= 2

    # -------- for mix pixels, but equal prob, find min prob.se
    df_prob_se_mix_equal_prob = df_prob_se.loc[prob_equal_idx]
    # reassign columns not in nlargest columns as 255, which should be masked out
    # we only need to find the minium prob.se in nlargest columns
    df_prob_se_mix_equal_prob = df_prob_se_mix_equal_prob.where(df_mask, other=255)

    prob_equal_idxmin = df_prob_se_mix_equal_prob.idxmin(axis=1)  # find min prob.se
    prob_equal_values = prob_equal_idxmin.values  # the corresponding column name are the final class
    df_agg = _retrieve_and_set_agg_values(prob_equal_idx, prob_equal_values, ids,
                                          df_prob, df_prob_se, df_agg)
    return df_agg


def write_agg_output(ref_file, out_agg: RfAggregateImg, df_agg, height, width, nodata=const.UInt8_NoData):
    file_util.mkdir_for_file(out_agg.prob_file)
    file_util.mkdir_for_file(out_agg.prob_se_file)
    file_util.mkdir_for_file(out_agg.mask_file)

    # scale prob and se to UInt16 by 1000 for probability threshold statistics with 0.001 interval
    scale = 1000
    prob = (df_agg[COL_PROB].values * scale).round(0).astype(np.uint16)
    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.prob_file, prob, height=height, width=width,
                                      gdal_dtype=gdal.GDT_UInt16, noData=const.UInt16_NoData)

    prob_se = (df_agg[COL_PROB_SE].values * scale).round(0).astype(np.uint16)
    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.prob_se_file, prob_se, height=height, width=width,
                                      gdal_dtype=gdal.GDT_UInt16, noData=const.UInt16_NoData)

    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.mask_file, df_agg[COL_MASK].values,
                                      height=height, width=width, noData=nodata)


def read_input_data(params: AggParameters, xoff=0, yoff=0, xsize=None, ysize=None, with_mask=False):
    bin_classes = params.binary_classes
    ids = []
    names = []
    df_prob = pd.DataFrame()
    df_prob_se = pd.DataFrame()
    df_mask = pd.DataFrame()
    for bin_class in bin_classes:
        idx = bin_class.idx
        name = bin_class.name
        ids.append(idx)
        names.append(name)
        df_prob[idx] = gdal_func.readFile2Arr1d(bin_class.prob_file, 1, xoff, yoff, xsize, ysize)
        df_prob_se[idx] = gdal_func.readFile2Arr1d(bin_class.prob_se_file, 1, xoff, yoff, xsize, ysize)

    if with_mask:
        df_mask[COL_MASK] = gdal_func.readFile2Arr1d(params.aggregate_class.mask_file, 1, xoff, yoff, xsize, ysize)

    input_data = AggregateInputData(ids, names, df_pred=None, df_prob=df_prob, df_prob_se=df_prob_se, df_mask=df_mask)
    return input_data


def aggregate_with_chunk(input_data: AggregateInputData,
                         is_chunk_mode=IS_CHUNK_MODE,
                         memory_limit_mb=MEMORY_LIMIT_MB):
    logger.info("aggregate_with_chunk, is_chunk_mode: %s, memory_limit_mb: %s" % (is_chunk_mode, memory_limit_mb))
    sample_df = input_data.df_prob
    if not is_chunk_mode:
        return core_do_aggregation(input_data)

    # else process in chunks for single batch, Assumes double precision float
    row_bytes = sys.getsizeof(sample_df.iloc[0])
    chunk_rows = int((memory_limit_mb * _1MB) / row_bytes)
    if chunk_rows == 0:
        min_limit = row_bytes
        raise ValueError("memory_limit provided is too small. For these dimensions, memory_limit must "
                         + "be greater than or equal to %.3e" % min_limit)
    chunk_edges = np.arange(0, sample_df.shape[0] + chunk_rows, chunk_rows)
    inds = range(sample_df.shape[0])
    chunks = [
        inds[chunk_edges[i]: chunk_edges[i + 1]] for i in range(len(chunk_edges) - 1)
    ]
    n_chunks = len(chunks)
    logger.info("aggregate_with_chunk, row_bytes: %s, n_chunks: %s, chunk_rows: %s" % (row_bytes, n_chunks, chunk_rows))
    res_df_agg = []
    i = 0
    for chunk in chunks:
        i += 1
        logger.debug("aggregate_with_chunk, %s/%s aggregating..." % (i, n_chunks))

        cur_input_data = AggregateInputData(input_data.ids, input_data.names,
                                            df_pred=None,
                                            df_prob=input_data.df_prob.loc[chunk],
                                            df_prob_se=input_data.df_prob_se.loc[chunk])
        tmp_df_agg = core_do_aggregation(cur_input_data)
        res_df_agg.append(tmp_df_agg)

    df_agg = pd.concat(res_df_agg)
    logger.info("aggregate_with_chunk done, n_chunks: %s" % n_chunks)
    return df_agg


def do(conf, with_overwrite=False):
    params = AggParameters(conf)
    agg_class = params.aggregate_class

    if not with_overwrite:
        if file_util.exists(agg_class.pred_file) \
                or file_util.exists(agg_class.prob_file) \
                or file_util.exists(agg_class.prob_se_file) \
                or file_util.exists(agg_class.mask_file):
            logger.warning("some outfile exist, skip., agg_class: %s" % agg_class)
            return

    input_data = read_input_data(params)
    df_agg = aggregate_with_chunk(input_data)
    ref_file = params.reference_tif
    img_info = ImgBasicInfo(ref_file)
    logger.debug("write agg output...")
    write_agg_output(ref_file, agg_class, df_agg, img_info.height, img_info.width)


def main():
    parser = argparse.ArgumentParser(description="agg binary class with max probability")
    parser.add_argument("-c",
                        "--conf_yml",
                        required=True,
                        help="yaml config file which defines input and output classes and files")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    conf = args.conf_yml
    with_overwrite = args.with_overwrite

    do(conf, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("max_prob_aggregate start...")
        main()
        logger.info("max_prob_aggregate done, running_time: %s" % (datetime.now() - begin_time))
        logger.info("exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
