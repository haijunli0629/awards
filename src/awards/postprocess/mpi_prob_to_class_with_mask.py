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


def core_prob_to_class_with_mask(arr, arr_mask, class_ids, prob_thresholds):
    logger.info("core_prob_to_class_with_mask, class_ids: %s, prob_thresholds: %s" % (class_ids, prob_thresholds))
    df = pd.DataFrame()
    df[COL_MASK] = arr_mask
    df[COL_PROB] = arr
    df[COL_CLASS_ID] = arr_mask  # initial class ids, copy from mask
    cnt = len(class_ids)
    for i in range(0, cnt, 1):
        a_id = class_ids[i]
        prob = prob_thresholds[i]
        logger.info("core_prob_to_class_with_mask, current class_id: %s, current prob: %s" % (a_id, prob))
        # keep the class id where prob >= threshold
        # tmp_pos_df = df[(df[COL_MASK] == a_id) & (df[COL_PROB] >= prob)]
        # change class id as 0 where prob < threshold
        tmp_neg_df = df[(df[COL_MASK] == a_id) & (df[COL_PROB] < prob)]
        tmp_neg_index = tmp_neg_df.index
        df.loc[tmp_neg_index, COL_CLASS_ID] = OTHER_CLASS_ID

    return df[COL_CLASS_ID].to_numpy()


def do(infile, maskfile, outfile, class_ids, prob_thresholds, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr_mask = gdal_func.readFile2Arr1d(maskfile)
    arr = gdal_func.readFile2Arr1d(infile)
    arr_classes = core_prob_to_class_with_mask(arr, arr_mask, class_ids, prob_thresholds)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=infile, outfile=outfile, arr1d=arr_classes, noData=255)


def run_batch(indir, maskdir, outdir, cur_tiles, class_ids, prob_thresholds, with_overwrite):
    i = 0
    cnt = len(cur_tiles)
    for tile in cur_tiles:
        i += 1
        logger.info(f"rank: {rank}/{rank_size}, {i}/{cnt}, tile: {tile}")
        infile = f"{indir}/{tile}.prob.tif"
        maskfile = f"{maskdir}/{tile}.mask.tif"
        outfile = f"{outdir}/{tile}.pred.tif"
        do(infile, maskfile, outfile, class_ids, prob_thresholds, with_overwrite)


def do_parallel(indir, maskdir, outdir, tiles_list, class_ids, prob_thresholds, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_tiles = np.array(tiles_list)[batch_idx_in_rank]
    run_batch(indir, maskdir, outdir, cur_tiles, class_ids, prob_thresholds, with_overwrite)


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
    parser.add_argument("-class_ids",
                        "--class_ids",
                        type=int,
                        nargs='+',
                        required=True,
                        help="target classes ids list in mask and output class file")
    parser.add_argument("-prob_thresholds",
                        "--prob_thresholds",
                        type=int,
                        nargs='+',
                        required=True,
                        help="probability threholds list, which must be corresponding with the target classes ids list")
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
    class_ids = args.class_ids
    prob_thresholds = args.prob_thresholds
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    if len(class_ids) != len(prob_thresholds):
        raise ValueError("class_ids (%s) and prob_thresholds (%s) must have same length!"
                         % (class_ids, prob_thresholds))

    do_parallel(indir, maskdir, outdir, tiles_list, class_ids, prob_thresholds, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_prob_to_class_with_mask starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_prob_to_class_with_mask all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
