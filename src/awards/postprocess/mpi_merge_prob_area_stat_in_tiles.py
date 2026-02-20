#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#


import argparse
import logging
import sys
from datetime import datetime

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.postprocess import mpi_cal_prob_area_chunk_with_mask
from awards.postprocess.core.cal_prob_area_with_clz_bnd_stra_masks_in_tile import COLS_GROUP_CLZ_BND_STRA
from awards.util import args_util, mpi_util

SUFFIX = ".prob.10m.tif"

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

import faulthandler; faulthandler.enable()


def run_batch(indir, tiles, outfile):
    cnt = len(tiles)
    i = 0
    list_df = []
    for tile in tiles:
        i += 1
        infile = "%s/%s.csv" % (indir, tile)
        logger.info("rank: %s/%s, %s/%s, tile: %s, infile: %s" % (rank, rank_size, i, cnt, tile, infile))
        tmp_df_area = pd.read_csv(infile)
        list_df.append(tmp_df_area)

    # merge dataframes and summarize column values
    df_area = pd.concat(list_df).groupby(COLS_GROUP_CLZ_BND_STRA).sum().reset_index()

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_area)
    mpi_cal_prob_area_chunk_with_mask.gather_and_write(send_obj, ROOT, outfile, cols_group=COLS_GROUP_CLZ_BND_STRA)

    # df_area = pd.concat(list_df).groupby(COL_MASK).sum().reset_index()
#
    # # gathers data in root rank, send data as a tuple
    # send_obj = (rank, df_area)
    # mpi_cal_prob_area_chunk_with_mask.gather_and_write(send_obj, ROOT, outfile, cols_group=COL_MASK)



def do_parallel(indir, tiles, outfile):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(indir, cur_tiles, outfile)


def main():
    parser = argparse.ArgumentParser(description="MPI: calculate probability area with mask in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="outfile")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    outfile = args.outfile

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, tiles_list, outfile)


if __name__ == '__main__':
    try:
        logger.info("mpi_merge_prob_area_stat_in_tiles starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_merge_prob_area_stat_in_tiles all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
