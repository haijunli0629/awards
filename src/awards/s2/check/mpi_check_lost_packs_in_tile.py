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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.s2.check import check_lost_packs_in_safe
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)


comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(cur_safe_dirs):
    cnt = len(cur_safe_dirs)
    i = 0
    res_set = set()
    for safe_dir in cur_safe_dirs:
        i += 1
        logger.info(f"rank: {rank}/{rank_size}, safe: {i}/{cnt}, {safe_dir}")
        occured, safe_dir, num = check_lost_packs_in_safe.do(safe_dir)
        if occured:
            res_set.add((occured, safe_dir, num))

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, list(res_set))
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
            for occured, safe_dir, num in all_list:
                logger.error(f"summary, found lost packs, safe: {safe_dir}, num: {num}")
        else:
            logger.info("summary, no lost packs")


def do_parallel(indir):
    safe_dirs = file_util.scan_dirs(f"{indir}", suffix=".SAFE", recursive=False)
    total_cnt = len(safe_dirs)  # number of batches
    cur_safe_dirs = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, safe_dirs)
    run_batch(cur_safe_dirs)


def main():
    parser = argparse.ArgumentParser(description="MPI - check lost packets in all SAFEs in a UTM tile")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="UTM tile dir of SAFEs")
    args_util.add_arg_for_tiles(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir

    do_parallel(indir)


if __name__ == '__main__':
    try:
        logger.info("mpi_check_lost_packs starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_check_lost_packs all done. running_time: %s" % (datetime.now() - begin_time))
        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)
