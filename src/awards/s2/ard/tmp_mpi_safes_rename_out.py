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

from awards.s2.ard.one_safe import tmp_rename_out
from awards.util import args_util, mpi_util

logger = logging.getLogger(__name__)
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def run_batch(dirs):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s," %(rank, i, cnt, safe_dir))
        try:
            tmp_rename_out.do(safe_dir)
        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(dirs):
    total_cnt = len(dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs)


def main():
    parser = argparse.ArgumentParser(description="rename out.ard")
    parser.add_argument("-i",
                        "--indirs",
			            nargs="+",
                        required=True,
                        help="input dirs of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indirs = args.indirs

    do_parallel(indirs)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("tmp_mpi_safes_rename_out starting...")
        main()
        logger.info("tmp_mpi_safes_rename_out done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
