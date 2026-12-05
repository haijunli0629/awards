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

from awards.common import yml_logging
from awards.s2.preprocess.one_safe import process_one_safe
from awards.util import args_util, file_util, mpi_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(dirs, with_overwrite=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        try:
            process_one_safe.do(safe_dir, with_overwrite)
        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(indir, pattern, with_overwrite=False):
    dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=False)
    tgt_dirs = []
    if pattern is not None:
        for adir in dirs:
            if pattern in adir:
                tgt_dirs.append(adir)
    else:
        tgt_dirs = dirs

    total_cnt = len(tgt_dirs)  # number of batches
    if total_cnt == 0:
        logger.warning(f"no SAFE dirs matched pattern ({pattern}) in indir ({indir}), skip.")
        return
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(tgt_dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="process for SAFE list in r20m and r10m")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dirs of SAFE directory")
    parser.add_argument("-p",
                        "--pattern",
                        help="target pattern of SAFE directory")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    pattern = args.pattern
    with_overwrite = args.with_overwrite
    do_parallel(indir, pattern, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        
        main()

        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort(1)
        sys.exit(-1)
