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

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.ml.agg.param import AggParameters, AggregateInputData, RfAggregateImg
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
    ids = list(input_data.ids)
    df_prob = input_data.df_prob[ids]
    df_prob_se = input_data.df_prob_se[ids]
    nodata = const.UInt8_NoData

    probs = df_prob.to_numpy()
    prob_ses = df_prob_se.to_numpy()
    n_rows = probs.shape[0]
    if n_rows == 0 or len(ids) == 0:
        return pd.DataFrame(
            {
                COL_MASK: np.full((n_rows,), nodata, dtype=np.uint8),
                COL_PROB: np.full((n_rows,), nodata, dtype=np.uint8),
                COL_PROB_SE: np.full((n_rows,), nodata, dtype=np.uint8),
            },
            index=df_prob.index,
        )
    class_ids = np.asarray(ids, dtype=np.uint8)

    # Mask UInt8_NoData (255) before selecting max probability & minimum prob_se tie-breaker
    valid = (probs != nodata) & np.isfinite(probs)
    any_valid = valid.any(axis=1)

    masked_probs = np.where(valid, probs.astype(np.float64), -1.0)
    max_prob = masked_probs.max(axis=1, keepdims=True)
    is_tied_max = valid & (masked_probs == max_prob)

    valid_se = is_tied_max & (prob_ses != nodata) & np.isfinite(prob_ses)
    # Break max-prob ties by lowest prob_se (fall back to YAML class order if prob_se is also tied/missing)
    masked_se = np.where(valid_se, prob_ses.astype(np.float64), np.where(is_tied_max, 1e9, np.inf))
    win_col = np.argmin(masked_se, axis=1)

    row_arange = np.arange(n_rows)
    win_prob = probs[row_arange, win_col]
    win_se = prob_ses[row_arange, win_col]
    out_mask = np.where(any_valid, class_ids[win_col], nodata).astype(np.uint8)
    out_prob = np.where(any_valid & np.isfinite(win_prob), win_prob, nodata).astype(np.uint8)
    out_prob_se = np.where(any_valid & np.isfinite(win_se), win_se, nodata).astype(np.uint8)

    df_agg = pd.DataFrame(
        {
            COL_MASK: out_mask,
            COL_PROB: out_prob,
            COL_PROB_SE: out_prob_se,
        },
        index=df_prob.index,
    )
    return df_agg


def write_agg_output(ref_file, out_agg: RfAggregateImg, df_agg, height, width, nodata=const.UInt8_NoData):
    file_util.mkdir_for_file(out_agg.prob_file)
    file_util.mkdir_for_file(out_agg.prob_se_file)
    file_util.mkdir_for_file(out_agg.mask_file)

    prob = df_agg[COL_PROB].to_numpy().astype(np.uint8)
    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.prob_file, prob, height=height, width=width,
                                      gdal_dtype=gdal.GDT_Byte, noData=nodata)

    prob_se = df_agg[COL_PROB_SE].to_numpy().astype(np.uint8)
    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.prob_se_file, prob_se, height=height, width=width,
                                      gdal_dtype=gdal.GDT_Byte, noData=nodata)

    gdal_func.writeArr2TifWithRefFile(ref_file, out_agg.mask_file, df_agg[COL_MASK].to_numpy().astype(np.uint8),
                                      height=height, width=width, gdal_dtype=gdal.GDT_Byte, noData=nodata)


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
    if not is_chunk_mode or len(sample_df) == 0:
        return core_do_aggregation(input_data)

    if memory_limit_mb is None:
        memory_limit_mb = MEMORY_LIMIT_MB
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
        inds[chunk_edges[i]: chunk_edges[i + 1]]
        for i in range(len(chunk_edges) - 1)
        if len(inds[chunk_edges[i]: chunk_edges[i + 1]]) > 0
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
                                            df_prob=input_data.df_prob.iloc[chunk],
                                            df_prob_se=input_data.df_prob_se.iloc[chunk])
        tmp_df_agg = core_do_aggregation(cur_input_data)
        res_df_agg.append(tmp_df_agg)

    df_agg = pd.concat(res_df_agg)
    logger.info("aggregate_with_chunk done, n_chunks: %s" % n_chunks)
    return df_agg


def do(conf, with_overwrite=False):
    params = AggParameters(conf)
    agg_class = params.aggregate_class

    if not with_overwrite:
        if (agg_class.pred_file is not None and file_util.exists(agg_class.pred_file)) \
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
