#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#

import argparse
import logging
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.postprocess import diff_ref_pred
from awards.util import args_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

logger = logging.getLogger(__name__)


def run_batch(ref_dir, pred_dir, tiles, outdir, ref_tif_suffix=".tif", pred_tif_suffix=".tif",
              out_tif_suffix=".tif", with_overwrite=False):
    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        ref_file = f"{ref_dir}/{tile}{ref_tif_suffix}"
        pred_file = f"{pred_dir}/{tile}{pred_tif_suffix}"
        outfile = f"{outdir}/{tile}{out_tif_suffix}"
        logger.info(f"{i}/{cnt}, ref: {ref_file}, pred: {pred_file}, outfile: {outfile}")
        diff_ref_pred.do(ref_file, pred_file, outfile, with_overwrite)


def do_parallel(ref_dir, pred_dir, tiles, outdir, ref_tif_suffix=".tif", pred_tif_suffix=".tif",
                out_tif_suffix=".tif", with_overwrite=False):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(ref_dir, pred_dir, cur_tiles, outdir, ref_tif_suffix, pred_tif_suffix, out_tif_suffix, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-ref_dir",
                        "--ref_dir",
                        required=True,
                        help="reference dir")
    parser.add_argument("-ref_tif_suffix",
                        "--ref_tif_suffix",
                        required=False,
                        default=".tif",
                        help="reference tif suffix")
    parser.add_argument("-pred_dir",
                        "--pred_dir",
                        required=True,
                        help="prediction dir")
    parser.add_argument("-pred_tif_suffix",
                        "--pred_tif_suffix",
                        required=False,
                        default=".tif",
                        help="prediction tif suffix")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output outdir")
    parser.add_argument("-out_tif_suffix",
                        "--out_tif_suffix",
                        required=False,
                        default=".diff.tif",
                        help="prediction tif suffix")
    args_util.add_arg_for_tiles(parser)
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    ref_dir = args.ref_dir
    pred_dir = args.pred_dir
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    ref_tif_suffix = args.ref_tif_suffix
    pred_tif_suffix = args.pred_tif_suffix
    out_tif_suffix = args.out_tif_suffix

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do_parallel(ref_dir, pred_dir, tiles_list, outdir, ref_tif_suffix, pred_tif_suffix, out_tif_suffix, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_diff_ref_pred starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_diff_ref_pred all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
