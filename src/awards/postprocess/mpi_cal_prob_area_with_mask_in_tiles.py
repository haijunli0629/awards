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

from awards.common import const
from awards.postprocess import mpi_cal_prob_area_chunk_with_mask
from awards.postprocess.core import cal_prob_area_with_mask_in_tile
from awards.postprocess.core.cal_prob_area_in_tile import COL_MASK, COL_SUM
from awards.util import args_util, file_util, mpi_util

SUFFIX = ".prob.10m.tif"

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(indir, tiles, suffix, indir_mask, outdir, resolution, prob_limit, no_data_set,
              with_overwrite=False):
    cnt = len(tiles)
    i = 0
    list_df = []
    file_util.mkdir(outdir)
    for tile in tiles:
        i += 1
        infile = "%s/%s%s" % (indir, tile, suffix)
        mask = "%s/%s.tif" % (indir_mask, tile)
        out_csv = "%s/%s.csv" % (outdir, tile)
        logger.info("rank: %s/%s, %s/%s, tile: %s, infile: %s, mask: %s, outcsv: %s"
                    % (rank, rank_size, i, cnt, tile, infile, mask, out_csv))
        tmp_df_area = cal_prob_area_with_mask_in_tile.do(infile, mask, out_csv, resolution, prob_limit, tile,
                                                         no_data_set, with_overwrite)
        list_df.append(tmp_df_area)

    # merge dataframes and summarize column values
    df_area = pd.concat(list_df).groupby([COL_MASK]).sum().reset_index()
    arr_area_sum = df_area.sum(axis=1).values
    df_area[COL_SUM] = arr_area_sum

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_area)
    out_csv_all = "%s/all.tiles.csv" % outdir
    mpi_cal_prob_area_chunk_with_mask.gather_and_write(send_obj, ROOT, out_csv_all)


def do_parallel(indir, tiles, suffix, indir_mask, outdir, resolution, prob_limit, no_data_set, with_overwrite):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(indir, cur_tiles, suffix, indir_mask, outdir, resolution, prob_limit, no_data_set,
              with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: calculate probability area with mask in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="input prob tif suffix, default: prob.10m.tif")
    parser.add_argument("-indir_mask",
                        "--indir_mask",
                        required=True,
                        help="indir of grids mask")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=False,
                        help="pixel resolution in degree, default: 0.0001 degree (roughly 10 m)")
    parser.add_argument("-l",
                        "--prob_limit",
                        type=int,
                        required=False,
                        help="probability limit, default: 100 (for Byte values [0, 100])")
    parser.add_argument("-n",
                        "--no_data_list",
                        type=int,
                        nargs='+',
                        required=False,
                        help="batch size in image height, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    suffix = args.suffix
    indir_mask = args.indir_mask
    outdir = args.outdir
    resolution = args.resolution
    prob_limit = args.prob_limit
    no_data_list = args.no_data_list
    with_overwrite = args.with_overwrite

    if no_data_list is not None:
        no_data_set = set(no_data_list)
    else:
        no_data_set = set(const.UInt8_NoData)
    if suffix is None:
        suffix = SUFFIX

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, tiles_list, suffix, indir_mask, outdir, resolution, prob_limit, no_data_set, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_cal_prob_area_with_mask_in_tiles starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cal_prob_area_with_mask_in_tiles all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
