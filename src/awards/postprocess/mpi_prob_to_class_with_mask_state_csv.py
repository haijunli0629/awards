#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import gdal_func
from awards.postprocess.core.cal_prob_area_in_tile import COL_CLASS_ID, COL_MASK, COL_PROB
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def core_prob_to_class_with_mask(arr, arr_mask, csv, state, year, prob_no_data=255):
    df_prob = pd.read_csv(csv)
    df = pd.DataFrame()
    df[COL_MASK] = arr_mask
    df[COL_PROB] = arr
    df[COL_CLASS_ID] = arr_mask  # initial class ids, copy from mask
    for clz_id in [1, 2]:
        tgt_row = df_prob[(df_prob['clz_mask'] == clz_id) & (df_prob['abbr'] == state) & (df_prob['year'] == year)]
        prob = tgt_row['prob'].values[0]
        logger.info("core_prob_to_class_with_mask, current class_id: %s, current prob: %s" % (clz_id, prob))
        # keep the class id where prob >= threshold
        # tmp_pos_df = df[(df[COL_MASK] == a_id) & (df[COL_PROB] >= prob)]
        # change class id as 0 where prob < threshold
        tmp_neg_df = df[(df[COL_MASK] == clz_id) & (df[COL_PROB] < prob)]
        tmp_neg_index = tmp_neg_df.index
        df.loc[tmp_neg_index, COL_CLASS_ID] = OTHER_CLASS_ID

        tmp_nan_df = df[(df[COL_MASK] == clz_id) & (df[COL_PROB] == prob_no_data)]
        tmp_nan_index = tmp_nan_df.index
        df.loc[tmp_nan_index, COL_CLASS_ID] = OTHER_CLASS_ID

    return df[COL_CLASS_ID].to_numpy()


def do(infile, maskfile, outfile, csv, state, year, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr_mask = gdal_func.readFile2Arr1d(maskfile)
    arr = gdal_func.readFile2Arr1d(infile)
    arr_classes = core_prob_to_class_with_mask(arr, arr_mask, csv, state, year)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=infile, outfile=outfile, arr1d=arr_classes, noData=255)


def run_batch(indir, maskdir, outdir, cur_tiles, csv, state, year, with_overwrite):
    i = 0
    cnt = len(cur_tiles)
    for tile in cur_tiles:
        i += 1
        logger.info(f"rank: {rank}/{rank_size}, {i}/{cnt}, tile: {tile}")
        infile = f"{indir}/{tile}.prob.tif"
        maskfile = f"{maskdir}/{tile}.mask.tif"
        outfile = f"{outdir}/{tile}.pred.tif"
        do(infile, maskfile, outfile, csv, state, year, with_overwrite)


def do_parallel(indir, maskdir, outdir, tiles_list, csv, state, year, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_tiles = np.array(tiles_list)[batch_idx_in_rank]
    run_batch(indir, maskdir, outdir, cur_tiles, csv, state, year, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="convert probability layer to classes by thresholds with class mask")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-m",
                        "--maskdir",
                        required=True,
                        help="input dir of mask")
    parser.add_argument("-csv",
                        "--csv",
                        required=True,
                        help="summary csv file for all state/year probability")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="year")
    parser.add_argument("-state",
                        "--state",
                        required=True,
                        help="state")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    args_util.add_arg_for_tiles(parser)
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    maskdir = args.maskdir
    csv = args.csv
    year = args.year
    state = args.state

    outdir = args.outdir
    with_overwrite = args.with_overwrite
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do_parallel(indir, maskdir, outdir, tiles_list, csv, state, year, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_prob_to_class_with_mask_state_csv starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_prob_to_class_with_mask_state_csv all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
