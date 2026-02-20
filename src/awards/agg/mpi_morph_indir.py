#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.util import args_util, file_util, morph_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do_parallel(indir, outdir, close_kernel_pix, open_kernel_pix, with_overwrite=False):
    files = file_util.list_files(indir, suffix=".tif", recursive=False)

    total_cnt = len(files)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_files = np.array(files)[batch_idx_in_rank]
    run_batch(cur_files, outdir, close_kernel_pix, open_kernel_pix, with_overwrite)


def run_batch(files, outdir, close_kernel_pix, open_kernel_pix, with_overwrite=False):
    close_kernel = morph_util.kernel(close_kernel_pix)
    open_kernel = morph_util.kernel(open_kernel_pix)
    i = 1
    cnt = len(files)
    for infile in files:
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"
        logger.info(f"{i}/{cnt}, infile: {infile}, outfile: {outfile}")
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exist: {outfile}")
            continue

        # closing to fill the holes in the fields first; then opening to remove scatter pixels
        # morph_util.closing_and_opening(infile, outfile, close_kernel, open_kernel)

        # opening to remove scatter pixels first; then closing to fill the holes in the fields
        morph_util.opening_and_closing(infile, outfile, close_kernel, open_kernel)
        i += 1


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="")
    parser.add_argument("-close_kernel",
                        "--close_kernel",
                        required=False,
                        default=10,
                        type=int,
                        help="")
    parser.add_argument("-open_kernel",
                        "--open_kernel",
                        required=False,
                        default=5,
                        type=int,
                        help="")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    close_kernel = args.close_kernel
    open_kernel = args.open_kernel
    with_overwrite = args.with_overwrite

    do_parallel(indir, outdir, close_kernel, open_kernel, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_morph_indir start...")
        main()
        logger.info("mpi_morph_indir done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
