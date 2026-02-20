#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import logging
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import gen_overview
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = ".tif"


def run_batch(files, with_overwrite=False):

    cnt = len(files)
    i = 0
    for file in files:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, file))
        ovr_file = file + ".ovr"
        if not with_overwrite and file_util.exists(ovr_file):
            logger.warning("ovr exist, skipping: %s" % ovr_file)
            continue
        gen_overview.do(file)


def do_parallel(indir, in_suffix, with_overwrite):
    files = file_util.list_files(indir, in_suffix, recursive=False)
    total_cnt = len(files)  # number of batches
    cur_files = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, files)
    run_batch(cur_files, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="input prob tif suffix, default: .tif")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix = args.suffix
    with_overwrite = args.with_overwrite

    if suffix is None:
        suffix = SUFFIX
    do_parallel(indir, suffix, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_gen_overview starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_gen_overview all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
