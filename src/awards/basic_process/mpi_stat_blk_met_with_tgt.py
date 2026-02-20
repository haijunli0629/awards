#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/03/08 10:00
#
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI

from awards.common import gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

# TGT_VALS = [145, 146, 23, 24] # winter/spring wheat in US/CAN
# TGT_VALS = [1, 5] # corn/soy wheat in US


def _stat_blk(blk_id, blk_tgt_file, tgt_vals, met_conf, met_dir, met_subdir, outdir, with_overwrite=False):
    out_csv = f"{outdir}/{blk_id}.csv"
    file_util.mkdir_for_file(out_csv)
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"out_csv exist: {out_csv}, skip...")
        return

    met_bands = file_util.read_lines(met_conf)
    logger.info(f"{rank}/{rank_size}, blk_id: {blk_id}, tgt: {blk_tgt_file}, met_bands: {met_bands}")
    arr_tgt = gdal_func.readFile2Arr1d(blk_tgt_file)
    df = pd.DataFrame()
    df['tgt'] = arr_tgt
    df['blk'] = blk_id

    blk_met_dir = f"{met_dir}/{blk_id}/{met_subdir}"
    for met in met_bands:
        logger.info(f"{rank}/{rank_size}, blk_id: {blk_id}, read met: {met}")
        met_files = file_util.list_files(blk_met_dir, f"{met}.tif", recursive=False)
        if len(met_files) != 1:
            raise ValueError(f"multiple or zero files found for met ({met}), met_files: {met_files}")
        met_file = met_files[0]
        logger.info(f"{rank}/{rank_size}, blk_id: {blk_id}, read met_file: {met_file}")
        df[met] = gdal_func.readFile2Arr1d(met_file)

    df = df[df['tgt'].isin(tgt_vals)]  # only extract ndvi for target classes
    if len(df) == 0:
        df['tgt'] = "None"
        for met in met_bands:
            df[met] = None
        df['blk'] = blk_id

    df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.0f')
    logger.info(f"{rank}/{rank_size}, saved: {out_csv}")


def run_batch(indir_tgt, tgt_vals, tgt_prefix, met_conf, met_dir, met_subdir, blk_ids, outdir, with_overwrite=False):
    for blk_id in blk_ids:
        files = file_util.list_files_of(indir_tgt, prefix=f"{tgt_prefix}{blk_id}", suffix=".tif", recursive=False)
        if len(files) == 0:
            raise ValueError(f"not tgt file found indir {indir_tgt}, blk: {blk_id}")
        blk_tgt_file = files[0]
        try:
            _stat_blk(blk_id, blk_tgt_file, tgt_vals, met_conf, met_dir, met_subdir, outdir,
                      with_overwrite=with_overwrite)
        except Exception as e:
            logger.error(f"exception for blk: {blk_id}, {blk_tgt_file}")
            logger.exception(e)


def do_parallel(indir_tgt, tgt_vals, tgt_prefix, met_conf, met_dir, met_subdir, blk_ids, outdir, with_overwrite):
    total_cnt = len(blk_ids)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_cur = np.asarray(blk_ids)[batch_idx_in_rank]
    run_batch(indir_tgt, tgt_vals, tgt_prefix, met_conf, met_dir, met_subdir, arr_cur, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-tgt_indir",
                        "--tgt_indir",
                        required=True,
                        help="input dir of target files, e.g., corn/soy crop mask in blocks")
    parser.add_argument("-tgt_prefix",
                        "--tgt_prefix",
                        required=False,
                        default="",
                        help="tgt_prefix")
    parser.add_argument("-tgt_vals",
                        "--tgt_vals",
                        required=True,
                        type=int,
                        nargs='+',
                        help="tgt_vals")
    parser.add_argument("-met_conf",
                        "--met_conf",
                        required=True,
                        help="metrics list config")
    parser.add_argument("-met_indir",
                        "--met_indir",
                        required=True,
                        help="input dir of landsat ard")
    parser.add_argument("-met_subdir",
                        "--met_subdir",
                        required=False,
                        default="",
                        help="input dir of landsat ard")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    parser.add_argument("-blk_ids",
                        "--blk_ids",
                        nargs='+',
                        required=True,
                        help="blk ids, for example: H_01")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    tgt_indir = args.tgt_indir
    tgt_vals = args.tgt_vals
    tgt_prefix = args.tgt_prefix
    met_conf = args.met_conf
    met_indir = args.met_indir
    met_subdir = args.met_subdir
    outdir = args.outdir
    blk_ids = args.blk_ids
    with_overwrite = args.with_overwrite

    do_parallel(tgt_indir, tgt_vals, tgt_prefix, met_conf, met_indir, met_subdir, blk_ids, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_stat_blk_met_with_tgt starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_stat_blk_met_with_tgt all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
