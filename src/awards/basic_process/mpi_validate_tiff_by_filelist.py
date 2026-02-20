#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#




import argparse
import itertools
import logging
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import validate_tiff
from awards.util import mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(files):
    cnt = len(files)
    i = 0
    invalid_list = []
    for infile in files:
        i += 1
        logger.info("rank: %s, %s/%s, infile: %s" % (rank, i, cnt, infile))
        is_valid = validate_tiff.do(infile)
        if not is_valid:
            invalid_list.append(infile)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, invalid_list)
    gather_and_log(send_obj, ROOT)


def gather_and_log(send_obj, root):
    recv_obj = comm.gather(send_obj, root=root)
    if rank == root:
        logger.info("rank %s, sum up gathered statistics" % rank)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple = []
        for a_tup in recv_obj:
            tuple.append(a_tup)
            count += 1

        if count != rank_size:
            logger.error("count (%s) != rank_size (%s)" % (count, rank_size))

        # sort by rank
        tuple.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple]
        val_list = [i[1] for i in tuple]
        logger.debug("com_rank_list: %s" % rank_list)
        # concatenate arrays
        all_list = list(itertools.chain.from_iterable(val_list))

        cnt = len(all_list)
        if cnt > 0:
            logger.error("summary, invalid tiff cnt: %s" % (cnt))
            for file in all_list:
                logger.error("summary, invalid tiff: %s" % file)
        else:
            logger.info("summary, all valid")


def do_parallel(infile):
    with open(infile) as file:
        lines = [line.rstrip() for line in file]
    total_cnt = len(lines)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_files = np.asarray(lines)
    arr_cur = arr_files[batch_idx_in_rank]
    run_batch(arr_cur)


def main():
    parser = argparse.ArgumentParser(description="MPI - check validity for tiff files in directory")
    parser.add_argument("-f",
                        "--file",
                        required=True,
                        help="file containing a list of geotif files")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.info("Args: %s" % vars(args))
    file = args.file

    do_parallel(file)


if __name__ == '__main__':
    try:
        logger.info("mpi_validate_tiff_by_filelist starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_validate_tiff_by_filelist all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)

