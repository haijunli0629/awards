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

from awards.postprocess import diff_ref_pred_zonal_stat_norm_per
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

logger = logging.getLogger(__name__)


def run_batch(diff_dir, tiles, out_resolution, outdir, with_overwrite=False):
    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        diff_file = f"{diff_dir}/{tile}.diff.tif"
        logger.info(f"{i}/{cnt}, diff_file: {diff_file}")
        diff_ref_pred_zonal_stat_norm_per.do(tile, diff_file, out_resolution, outdir, with_overwrite)


def do_parallel(diff_dir, tiles, out_resolution, outdir, with_overwrite=False):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(diff_dir, cur_tiles, out_resolution, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-diff_dir",
                        "--diff_dir",
                        required=True,
                        help="difference files dir")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output outdir")
    parser.add_argument("-res",
                        "--out_resolution",
                        required=True,
                        type=float,
                        help="output resolution")
    args_util.add_arg_for_tiles(parser)
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    diff_dir = args.diff_dir
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    out_resolution = args.out_resolution

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    file_util.mkdir(outdir)

    do_parallel(diff_dir, tiles_list, out_resolution, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_diff_ref_pred_zonal_stat starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_diff_ref_pred_zonal_stat all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
