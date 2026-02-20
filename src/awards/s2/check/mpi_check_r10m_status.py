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

from awards.common.const import SAFE_SUFFIX
from awards.s2.check import check_r10m_status
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)


comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(safe_dirs):
    cnt = len(safe_dirs)
    i = 0
    tile_set = set()
    for a_dir in safe_dirs:
        i += 1
        logger.info("rank: %s, %s/%s, safe_dir: %s" % (rank, i, cnt, a_dir))
        is_success, tile = check_r10m_status._check_in_safe_dir(a_dir)
        if not is_success:
            tile_set.add(tile)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, list(tile_set))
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
            logger.error("r10m status, all unfinished tiles: %s " % sorted(all_list))
        else:
            logger.info("summary, all r10m processed and valid")


def do_parallel(indir, with_recursive):
    safe_dirs = file_util.scan_dirs(indir, suffix=SAFE_SUFFIX, recursive=with_recursive)
    total_cnt = len(safe_dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_safe_dirs = np.asarray(safe_dirs)
    arr_cur = arr_safe_dirs[batch_idx_in_rank]
    run_batch(arr_cur)


def main():
    parser = argparse.ArgumentParser(description="MPI - check r10m/out for tiff files in directory")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir containing tiff files")
    parser.add_argument("--with-recursive",
                        dest="with_recursive",
                        action='store_true',
                        help="whether to use recursive, default is False")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    with_recursive = args.with_recursive

    do_parallel(indir, with_recursive)


if __name__ == '__main__':
    try:
        logger.info("mpi_check_r10m_status starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_check_r10m_status all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
