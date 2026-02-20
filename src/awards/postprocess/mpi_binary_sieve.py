#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import argparse
import logging
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import binary_sieve
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = "prob.10m.tif"


def run_batch(indir, tiles, threshold, neighbour, outdir, suffix=None, with_overwrite=False):
    if suffix is None:
        suffix = SUFFIX

    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, tile))
        files = file_util.list_files_of(indir, prefix=tile, suffix=suffix, recursive=False)
        if len(files) != 1:
            raise ValueError("(%s) files found indir (%s), tile (%s), in_suffix (%s)" %
                             (len(files), indir, tile, suffix))

        infile = files[0]
        filename = file_util.get_filename_in_path(infile)
        outfile = "%s/%s" % (outdir, filename)
        binary_sieve.do(infile, threshold, neighbour, outfile, with_overwrite=with_overwrite, with_overview=False)


def do_parallel(indir, tiles, in_suffix, threshold, neighbour, outdir, with_overwrite):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(indir, cur_tiles, threshold, neighbour, outdir, suffix=in_suffix, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="input prob tif suffix, default: prob.10m.tif")
    parser.add_argument("-ts",
                        "--threshold",
                        type=int,
                        required=True,
                        help="threshold of pixels for Sieve")
    parser.add_argument("-tsn",
                        "--neighbour",
                        type=int,
                        required=False,
                        help="neighbour of pixels (4/8), default: 4")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    suffix = args.suffix
    threshold = args.threshold
    neighbour = args.neighbour
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, tiles_list, suffix, threshold, neighbour, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_binary_sieve starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_binary_sieve all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
