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

import numpy as np
import torch
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal
from torch.utils.data import DataLoader

from awards.ard.const import CROP_END_INTV, CROP_START_INTV, DEM_NAMES, LANDSAT_BAND_IDS, VI_NAMES
from awards.ard.landsat.transformer.const import (
    DEF_BATCH_SIZE,
    DEF_D_MODEL,
    DEF_DEVICE,
    DEF_DROPOUT,
    DEF_N_HEAD,
    DEF_N_LAYERS,
    GEN,
    N_CHANNEL,
    N_CLASS,
    N_STATIC,
    N_WORKER,
    PERSISTENT_WORKERS,
)
from awards.ard.landsat.transformer.core import (
    CropTransformer,
    InputDataset,
    collate_fn,
    count_parameters,
    predict_with_tensor,
    prepare_inputs,
    seed_worker,
)
from awards.common import const
from awards.rf.core.rf_img import LandsatTfMultiDirImgSpace
from awards.util import args_util, file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(img_space: LandsatTfMultiDirImgSpace, in_model, out_tif,
       batch_size_in_height=None, batch_size_in_width=None, with_overwrite=False,
       d_model=DEF_D_MODEL, nhead=DEF_N_HEAD, num_layers=DEF_N_LAYERS, dropout=DEF_DROPOUT,
       batch_size=DEF_BATCH_SIZE, device=DEF_DEVICE,
       num_workers=N_WORKER, pin_memory=True, persistent_workers=PERSISTENT_WORKERS):
    if not with_overwrite:
        if file_util.exists(f"{out_tif}"):
            logger.warning(f"out_tif exists, skip. out_tif: {out_tif}")
            return

    logger.info(f"load model: {in_model}")
    model = CropTransformer(in_channels=N_CHANNEL, static_dim=N_STATIC, n_classes=N_CLASS,
                            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout)
    model.load_state_dict(torch.load(in_model, weights_only=True, map_location=device))
    logger.info(f"model info: {model}")
    count_parameters(model)

    # ==================== read basic info, prepare for mpi running
    info = img_space.info
    height = info.height
    width = info.width
    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    logger.info("_batch_pred")
    # ============== prediction with standard error, mpi running ==========
    y_pred_tup_list = _batch_pred(img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                  model, batch_size, device, num_workers, pin_memory, persistent_workers)

    logger.info("gather_and_write_with_doys")
    # gathers data in root rank, send data as a tuple
    send_obj = (rank, y_pred_tup_list)
    file_util.mkdir_for_file(out_tif)
    mpi_util.gather_and_write(send_obj, ROOT, out_tif, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Byte, nodata=const.UInt8_NoData)


def _batch_pred(img_space: LandsatTfMultiDirImgSpace, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                model, batch_size=DEF_BATCH_SIZE, device=DEF_DEVICE, num_workers=N_WORKER,
                pin_memory=True, persistent_workers=PERSISTENT_WORKERS):
    t1 = datetime.now()
    logger.info("_batch_pred starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = img_space.info.width
    height = img_space.info.height
    # return tuple list (idx, xoff, yoff, arr2d), which will be used to write into tif file by blocks
    y_pred_tup_list = []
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
        df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        logger.info("prepare_inputs")
        X_seq, X_static, _ = prepare_inputs(df_input, start_intv=img_space.start_intv,
                                            end_intv=img_space.end_intv, shuffle=False)

        x_dataset = InputDataset(X_seq, X_static, None)
        x_loader = DataLoader(x_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers,
                              worker_init_fn=seed_worker, generator=GEN)

        logger.info("predict_with_tensor")
        tmp_pred = predict_with_tensor(model, x_loader, device)

        unique, counts = np.unique(tmp_pred, return_counts=True)
        logger.info("total_rows: %s, uniq target counts: %s" % (len(tmp_pred), dict(zip(unique, counts))))
        tmp_pred_2d = np.reshape(tmp_pred, (ysize, xsize))
        y_pred_tup_list.append((idx.idx, xoff, yoff, tmp_pred_2d))

    running_time = datetime.now() - t1
    logger.info("_batch_pred finished, rank: %s, idx_in_rank: %s, running_time: %s" %
                (rank, batch_idx_in_rank, running_time))
    return y_pred_tup_list


def main():
    parser = argparse.ArgumentParser(description="apply model to predict/classification (when features are "
                                                 "in multiple different dirs), generate tif")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="tile")
    parser.add_argument("-im",
                        "--in_model",
                        required=True,
                        help="input model to be applied to tiff")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="year")
    parser.add_argument("-indir_sr",
                        "--indir_sr",
                        required=True,
                        help="base input dir of SR for tiles (the block names are the sub-directories)")
    parser.add_argument("-indir_vi",
                        "--indir_vi",
                        required=True,
                        help="base input dir of VI for tiles (the block names are the sub-directories)")
    parser.add_argument("-indir_dem",
                        "--indir_dem",
                        required=True,
                        help="base input dir of DEM for tiles (the block names are the sub-directories)")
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
    parser.add_argument("-device",
                        "--device",
                        required=False,
                        default=DEF_DEVICE,
                        help="device")
    parser.add_argument("-d_model",
                        "--d_model",
                        required=False,
                        type=int,
                        default=DEF_D_MODEL,
                        help="d_model")
    parser.add_argument("-nhead",
                        "--nhead",
                        required=False,
                        type=int,
                        default=DEF_N_HEAD,
                        help="nhead")
    parser.add_argument("-n_layers",
                        "--n_layers",
                        required=False,
                        type=int,
                        default=DEF_N_LAYERS,
                        help="num_layers")
    parser.add_argument("-batch_size",
                        "--batch_size",
                        required=False,
                        type=int,
                        default=DEF_BATCH_SIZE,
                        help="batch_size")
    parser.add_argument("-o",
                        "--out_tif",
                        required=True,
                        help="output dir")
    parser.add_argument("-n_workers",
                        "--n_workers",
                        required=False,
                        type=int,
                        default=N_WORKER,
                        help="num_workers")
    parser.add_argument("--pin_memory",
                        dest="pin_memory",
                        action='store_true')
    parser.add_argument("--persistent_workers",
                        dest="persistent_workers",
                        action='store_true')
    parser.add_argument("-dropout",
                        "--dropout",
                        required=False,
                        type=float,
                        default=DEF_DROPOUT,
                        help="dropout")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tile = args.tile
    indir_sr = args.indir_sr
    indir_vi = args.indir_vi
    indir_dem = args.indir_dem
    in_model = args.in_model
    out_tif = args.out_tif
    year = args.year
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    device = args.device
    d_model = args.d_model
    nhead = args.nhead
    n_layers = args.n_layers
    batch_size = args.batch_size
    n_workers = args.n_workers
    pin_memory = args.pin_memory
    persistent_workers = args.persistent_workers
    dropout = args.dropout

    indir_dict = {
        rf_util.STR_SR: indir_sr,
        rf_util.STR_VI: indir_vi,
        rf_util.STR_DEM: indir_dem
    }
    logger.info("initialize RfMultiDirImgSpace..")
    img_space = LandsatTfMultiDirImgSpace(tile, indir_dict, year, start_intv=CROP_START_INTV, end_intv=CROP_END_INTV,
                                          band_ids=LANDSAT_BAND_IDS, vi_names=VI_NAMES, dem_names=DEM_NAMES)

    do(img_space, in_model, out_tif,
       batch_size_in_height=batch_size_in_height, batch_size_in_width=batch_size_in_width,
       with_overwrite=with_overwrite, d_model=d_model, nhead=nhead, num_layers=n_layers, dropout=dropout,
       batch_size=batch_size, device=device, num_workers=n_workers,
       pin_memory=pin_memory, persistent_workers=persistent_workers)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_predict_multi_dir start...")
        main()
        logger.info("mpi_predict_multi_dir done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
