#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging
import math
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal
from sklearn.ensemble import RandomForestClassifier

from awards.common import const
from awards.ml.rf.core import custom_rf
from awards.ml.rf.core.rf_img import RfMetMultiDirImgSpace
from awards.util import args_util, file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

IS_CHUNK_MODE = False
BATCH_SIZE_IN_HEIGHT = 1000
# only be used with chunk_mode, 14 mins for 1km mosaic tile
MEMORY_LIMIT_MB = 64
_1MB = 1024 * 1024
_1GB = 1024 * _1MB
PROB_THRESHOLD = 0.5


def do(rf_img_space: RfMetMultiDirImgSpace, in_model, out_tif, conf,
       is_chunk_mode=IS_CHUNK_MODE, memory_limit_mb=MEMORY_LIMIT_MB,
       batch_size_in_height=None, batch_size_in_width=None, with_prob=False, prob_out_tif=None,
       with_prob_se=False, prob_se_out_tif=None, with_overwrite=False, tgt_class_code=1, n_jobs=-1):
    if with_prob and prob_out_tif is None:
        raise ValueError("with_prob is True but prob_out_tif is None")
    if with_prob_se and prob_se_out_tif is None:
        raise ValueError("with_prob_se is True but prob_se_out_tif is None")

    if not with_overwrite:
        all_exist = file_util.exists(out_tif)
        if with_prob:
            all_exist = all_exist and (prob_out_tif is not None and file_util.exists(prob_out_tif))
        if with_prob_se:
            all_exist = all_exist and (prob_se_out_tif is not None and file_util.exists(prob_se_out_tif))
        if all_exist:
            logger.warning("outfile (%s) exists, skip." % out_tif)
            return

    # load pre-trained model file
    model = joblib.load(in_model)
    model.n_jobs = n_jobs
    logger.info("model: %s, params: %s" % (in_model, model.get_params()))

    # original feature columns defined in config file
    feat_cols = rf_util.get_conf_train_feats(conf)

    # ==================== cal se in all ranks in batch_size_in_height
    # ==================== read basic info, prepare for mpi running to cal rf se
    info = rf_img_space.info
    height = info.height
    width = info.width
    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    # calculate number of batches for MPI running
    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    y_pred_tup_list, y_prob_tup_list, y_prob_se_tup_list = _batch_pred(rf_img_space, batch_idx_in_rank,
                                                                       batch_size_in_height, batch_size_in_width,
                                                                       model, feat_cols,
                                                                       is_chunk_mode, memory_limit_mb, with_prob,
                                                                       with_prob_se, tgt_class_code)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, y_pred_tup_list)
    file_util.mkdir_for_file(out_tif)
    mpi_util.gather_and_write(send_obj, ROOT, out_tif, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)

    if with_prob:
        # write out probability layer
        send_obj = (rank, y_prob_tup_list)
        file_util.mkdir_for_file(prob_out_tif)
        mpi_util.gather_and_write(send_obj, ROOT, prob_out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)

    if with_prob_se:
        # write out the standard deviation layer
        send_obj = (rank, y_prob_se_tup_list)
        file_util.mkdir_for_file(prob_se_out_tif)
        mpi_util.gather_and_write(send_obj, ROOT, prob_se_out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)


def pred_with_chunk(df_input: pd.DataFrame, feat_cols,
                    model: RandomForestClassifier,
                    is_chunk_mode=IS_CHUNK_MODE, memory_limit_mb=MEMORY_LIMIT_MB,
                    with_prob=False, with_prob_se=False, tgt_class_code=1, nodata_list=None,
                    fill_nan_value=const.Int16_NoData):
    if memory_limit_mb is None:
        memory_limit_mb = MEMORY_LIMIT_MB
    if nodata_list is None:
        nodata_list = []
    logger.info("_pred_with_chunk, is_chunk_mode: %s, memory_limit_mb: %s" % (is_chunk_mode, memory_limit_mb))
    ini_rows = len(df_input)

    df_input_ini = rf_util.validate_df_fillnan_with_nodata(df_input, feat_cols, nodata_list=nodata_list,
                                                           fill_nan_value=fill_nan_value)

    feat_cols = list(feat_cols)
    arr_input_idx = df_input_ini.index
    x_input = df_input_ini[feat_cols]
    if len(x_input) == 0:
        y_pred = np.full((ini_rows,), const.UInt8_NoData, dtype=np.uint8)
        y_prob = np.full((ini_rows,), const.UInt8_NoData, dtype=np.uint8) if with_prob else None
        y_prob_se = np.full((ini_rows,), const.UInt8_NoData, dtype=np.uint8) if with_prob_se else None
        return y_pred, y_prob, y_prob_se

    y_pred = None
    y_prob = None
    y_prob_se = None
    if not is_chunk_mode:
        if with_prob or with_prob_se:
            y_prob, y_prob_se = custom_rf.pred_prob_with_se(model, x_input, with_se=with_prob_se,
                                                            tgt_class_code=tgt_class_code)
            y_pred = (np.array(y_prob) >= PROB_THRESHOLD).astype(np.uint8)
        else:
            y_pred = model.predict(x_input).astype(np.uint8)
    else:
        # else process in chunks for single batch, Assumes double precision float
        row_bytes = sys.getsizeof(x_input.iloc[0])
        chunk_rows = int((memory_limit_mb * _1MB) / row_bytes)

        if chunk_rows == 0:
            min_limit = row_bytes
            raise ValueError(f"memory_limit_mb ({memory_limit_mb}) provided is too small. For these dimensions, memory_limit must "
                             + f"be greater than or equal to row_bytes ({min_limit})")

        chunk_edges = np.arange(0, x_input.shape[0] + chunk_rows, chunk_rows)
        inds = range(x_input.shape[0])
        chunks = [
            inds[chunk_edges[i]: chunk_edges[i + 1]]
            for i in range(len(chunk_edges) - 1)
            if len(inds[chunk_edges[i]: chunk_edges[i + 1]]) > 0
        ]
        n_chunks = len(chunks)
        logger.debug("pred_with_chunk, row_bytes: %s, n_chunks: %s, chunk_rows: %s" % (row_bytes, n_chunks, chunk_rows))

        res_pred = []
        res_prob = []
        res_prob_se = []
        i = 0
        for chunk in chunks:
            i += 1
            logger.debug("_pred_with_chunk, %s/%s predicting..." % (i, n_chunks))
            cur_x_input = x_input.to_numpy()[chunk]
            if with_prob or with_prob_se:
                tmp_prob, tmp_prob_se = custom_rf.pred_prob_with_se(model, cur_x_input, with_se=with_prob_se,
                                                                    tgt_class_code=tgt_class_code)
                res_prob.append(tmp_prob)
                if with_prob_se:
                    res_prob_se.append(tmp_prob_se)
                # to save computation time, if with_prob, we calculate the pred by the threshold of 0.5
                tmp_pred = (np.array(tmp_prob) >= PROB_THRESHOLD).astype(np.uint8)
                res_pred.append(tmp_pred)
            else:
                tmp_pred = model.predict(cur_x_input).astype(np.uint8)
                res_pred.append(tmp_pred)

        y_pred = np.concatenate(res_pred, axis=0)  # byte
        if with_prob or with_prob_se:
            y_prob = np.concatenate(res_prob, axis=0)
        if with_prob_se:
            y_prob_se = np.concatenate(res_prob_se, axis=0)

    logger.info("_pred_with_chunk done, is_chunk_mode: %s" % is_chunk_mode)
    # restore with initial index, used to write tif
    y_pred = rf_util.restore_pred(ini_rows, y_pred, arr_input_idx, nodata=const.UInt8_NoData, dtype=np.uint8)

    scale = 100
    if with_prob:
        # scale to 0-100, as byte
        y_prob = (y_prob * scale).round(0).astype(np.uint8)
        y_prob = rf_util.restore_pred(ini_rows, y_prob, arr_input_idx, nodata=const.UInt8_NoData, dtype=np.uint8)
    else:
        y_prob = None
    if with_prob_se:
        y_prob_se = (y_prob_se * scale).round(0).astype(np.uint8)
        y_prob_se = rf_util.restore_pred(ini_rows, y_prob_se, arr_input_idx, nodata=const.UInt8_NoData, dtype=np.uint8)
    else:
        y_prob_se = None

    # when all non-DEM input features are NoData, preserve UInt8_NoData (255) on pred/prob/prob_se
    check_cols = [c for c in x_input.columns if c not in ("dem10", "aspect10", "slope10")]
    if len(check_cols) > 0:
        nodata_sentinel = fill_nan_value if fill_nan_value is not None else const.Int16_NoData
        all_nodata_mask = (x_input[check_cols].to_numpy() == nodata_sentinel).all(axis=1)
        nan_pos = arr_input_idx[all_nodata_mask]
        y_pred[nan_pos] = const.UInt8_NoData
        if y_prob is not None:
            y_prob[nan_pos] = const.UInt8_NoData
        if y_prob_se is not None:
            y_prob_se[nan_pos] = const.UInt8_NoData

    return y_pred, y_prob, y_prob_se


def _batch_pred(rf_img_space: RfMetMultiDirImgSpace, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                model, feat_cols, is_chunk_mode, memory_limit_mb, with_prob=False, with_prob_se=False,
                tgt_class_code=1):
    """ make prediction in batch mode"""
    t1 = datetime.now()
    logger.info("_batch_pred starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = rf_img_space.info.width
    height = rf_img_space.info.height
    # return tuple list (idx, xoff, yoff, arr2d), which will be used to write into tif file by blocks
    y_pred_tup_list = []
    y_prob_tup_list = []
    y_prob_se_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("_batch_pred, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (rank, i, cnt, xoff, yoff, xsize, ysize,
                     batch_size_in_width, batch_size_in_height))
        df_input = rf_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        tmp_pred, tmp_y_prob, tmp_y_prob_se = pred_with_chunk(df_input, feat_cols, model, is_chunk_mode,
                                                                      memory_limit_mb, with_prob, with_prob_se,
                                                                      tgt_class_code=tgt_class_code)
        tmp_pred_2d = np.reshape(tmp_pred, (ysize, xsize))
        y_pred_tup_list.append((idx.idx, xoff, yoff, tmp_pred_2d))
        if with_prob:
            tmp_prob_2d = np.reshape(tmp_y_prob, (ysize, xsize))
            y_prob_tup_list.append((idx.idx, xoff, yoff, tmp_prob_2d))
        if with_prob_se:
            tmp_prob_se_2d = np.reshape(tmp_y_prob_se, (ysize, xsize))
            y_prob_se_tup_list.append((idx.idx, xoff, yoff, tmp_prob_se_2d))

    running_time = datetime.now() - t1
    logger.info("_batch_pred finished, rank: %s, idx_in_rank: %s, running_time: %s" %
                (rank, batch_idx_in_rank, running_time))
    return y_pred_tup_list, y_prob_tup_list, y_prob_se_tup_list


def main():
    parser = argparse.ArgumentParser(description="apply model to predict/classification and generate tif")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="utm tile, e.g. 51TYN")
    parser.add_argument("-im",
                        "--in_model",
                        required=True,
                        help="input model to be applied to tiff")
    parser.add_argument("-ot",
                        "--out_tif",
                        required=True,
                        help="output tiff for prediction")
    parser.add_argument("-c",
                        "--conf",
                        required=True,
                        help="config file which defines metrics list")
    parser.add_argument("--chunk_mode",
                        dest="is_chunk_mode",
                        action='store_true',
                        help="whether to calculate in chunks, default is False")
    parser.add_argument("-memory_limit_mb",
                        "--memory_limit_mb",
                        type=int,
                        required=False,
                        help="single chunk input data memory limit in Mb, should be integer, default is 64 Mb, "
                             "only will be used when is_chunk_mode is True")
    parser.add_argument("--with-prob",
                        dest="with_prob",
                        action='store_true',
                        help="whether to predict with probability layer, default: False")
    parser.add_argument("--with-prob-se",
                        dest="with_prob_se",
                        action='store_true',
                        help="whether to predict with probability standard error layer, default: False")
    parser.add_argument("-ot_prob",
                        "--prob_out_tif",
                        required=False,
                        help="output tiff for probability layer")
    parser.add_argument("-ot_prob_se",
                        "--prob_se_out_tif",
                        required=False,
                        help="output tiff for probability standard error layer")
    parser.add_argument("-indir_met",
                        "--indir_met",
                        required=True,
                        help="base input dir of metrics for tiles (the block names are the sub-directories)")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height, a MPI process for each batch")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    parser.add_argument("-tgt_class_code",
                        "--tgt_class_code",
                        type=int,
                        default=1,
                        required=False,
                        help="target class code in prediction, default: 1; but for binary classification for corn "
                             "and soy: 1-corn, 2-soy")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tile = args.tile
    indir_met = args.indir_met
    in_model = args.in_model
    out_tif = args.out_tif
    conf = args.conf
    is_chunk_mode = args.is_chunk_mode
    memory_limit_mb = args.memory_limit_mb
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_prob = args.with_prob
    with_prob_se = args.with_prob_se
    prob_out_tif = args.prob_out_tif
    prob_se_out_tif = args.prob_se_out_tif
    with_overwrite = args.with_overwrite
    tgt_class_code = args.tgt_class_code

    indir_dict = {
        rf_util.STR_MET: indir_met,
    }
    rf_img_space = RfMetMultiDirImgSpace(tile, indir_dict, conf, with_dem=False)

    do(rf_img_space, in_model, out_tif, conf,
       is_chunk_mode, memory_limit_mb, batch_size_in_height, batch_size_in_width,
       with_prob, prob_out_tif, with_prob_se, prob_se_out_tif, with_overwrite, tgt_class_code)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("start...")

        main()
        
        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
