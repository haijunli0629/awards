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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import reverse_north
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(files, outdir, with_overwrite=False):
    cnt = len(files)
    i = 0
    for infile in files:
        i += 1
        filename = file_util.get_filename_in_path(infile)
        outfile = "%s/%s" % (outdir, filename)
        logger.info("rank: %s, %s/%s, infile: %s, outfile: %s" % (rank, i, cnt, infile, outfile))
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("rank: %s, %s/%s, outfile exists: %s, skip." % (rank, i, cnt, outfile))
            continue

        reverse_north.do(infile, outfile)


def do_parallel(indir, outdir, with_overwrite):
    files = file_util.list_files(indir, ".tif", recursive=False)
    total_cnt = len(files)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_files = np.asarray(files)
    arr_cur = arr_files[batch_idx_in_rank]
    run_batch(arr_cur, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - reverse north direction for tiff files in directory")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir containing tiff files")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do_parallel(indir, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_reverse_north starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_reverse_north all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")    
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
