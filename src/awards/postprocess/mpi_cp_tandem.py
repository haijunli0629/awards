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
import os
import shutil
import sys
from datetime import datetime

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = ".tif"


def run_batch(indir, in_filename, out_suffix, outdir, cur_tiles, tile_csv, with_overwrite=False):
    # df: tandem, nasadem
    df = pd.read_csv(tile_csv)
    cnt = len(cur_tiles)
    i = 0
    for nasadem_tile in cur_tiles:
        i += 1
        logger.info("rank: %s/%s, %s/%s, nasadem: %s" % (rank, rank_size, i, cnt, nasadem_tile))
        tandem_tile = df[df['nasadem'] == nasadem_tile]['tandem'].values[0]

        # df[df['nasadem'] == 'N05_E001']['tandem'].values[0]
        # tandem10/000E_30N/dem10.tif
        src_file = "%s/%s/%s" % (indir, tandem_tile, in_filename)
        # N53E125/1m.10m/N53E125.Elevation.tif
        tgt_file = "%s/%s/1m.10m/%s%s" % (outdir, nasadem_tile, nasadem_tile, out_suffix)

        if not with_overwrite and file_util.exists(tgt_file):
            logger.warning("outfile exist, skipping: %s" % tgt_file)
            continue
        shutil.copy(src_file, tgt_file)
        logger.info("done, rank: %s/%s, %s/%s, nasadem: %s, tandem: %s" % (
            rank, rank_size, i, cnt, nasadem_tile, tandem_tile))


def do_parallel(indir, in_filename, out_suffix, outdir, tiles_list, tile_csv, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles_list)
    run_batch(indir, in_filename, out_suffix, outdir, cur_tiles, tile_csv, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    parser.add_argument("-f",
                        "--filename",
                        required=True,
                        help="tandem tif filename, eg: dem10.tif")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    parser.add_argument("-out_suffix",
                        "--out_suffix",
                        required=True,
                        help="out file suffix")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_tiles(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    filename = args.filename
    outdir = args.outdir
    out_suffix = args.out_suffix
    with_overwrite = args.with_overwrite
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    tile_csv = cur_dir + '/../config/tandem.nasadem.tiles.csv'
    do_parallel(indir, filename, out_suffix, outdir, tiles_list, tile_csv, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_cp_tandem starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cp_tandem all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
