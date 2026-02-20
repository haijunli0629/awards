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

from awards.common import const
from awards.s2.preprocess import mpi_proc_safes_delete
from awards.s2.preprocess.one_safe import nbar, nbar_with_mask, process_one_safe
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(dirs, batch_size_in_height, batch_size_in_width, with_overwrite=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        if not with_overwrite:
            flags = file_util.list_files(safe_dir, const.SUFFIX_ALL_IN_ONE_SUCCESS, recursive=False)
            if len(flags) > 0:
                flagfile = flags[-1]
                logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
                return
        try:
            logger.info("rank: %s, %s/%s, %s, with_overwrite: %s, process_one_safe..." % (rank, i, cnt, safe_dir, with_overwrite, ))
            process_one_safe.do(safe_dir, with_overwrite)

            logger.info("rank: %s, %s/%s, %s, with_overwrite: %s, nbar..." % (rank, i, cnt, safe_dir, with_overwrite, ))
            nbar.do(safe_dir, with_mpi=True, batch_size_in_height=batch_size_in_height,
                    batch_size_in_width=batch_size_in_width, with_overwrite=with_overwrite)

            logger.info("rank: %s, %s/%s, %s, with_overwrite: %s, nbar_with_mask..." % (rank, i, cnt, safe_dir, with_overwrite, ))
            nbar_with_mask.do(safe_dir, with_overwrite=with_overwrite)

            logger.info("rank: %s, %s/%s, %s, with_overwrite: %s, mpi_proc_safes_delete..." % (rank, i, cnt, safe_dir, with_overwrite, ))
            mpi_proc_safes_delete.delete_for_one_safe(safe_dir)

            flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_ALL_IN_ONE_SUCCESS)
            logger.info("process done: %s" % flag_file)

        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(indir, pattern, batch_size_in_height, batch_size_in_width, with_overwrite=False):
    dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=False)
    tgt_dirs = []
    if pattern is not None:
        for adir in dirs:
            if pattern in adir:
                tgt_dirs.append(adir)
    else:
        tgt_dirs = dirs

    total_cnt = len(tgt_dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, batch_size_in_height, batch_size_in_width, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="process for SAFE list in r20m and r10m")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dirs of SAFE directory")
    parser.add_argument("-p",
                        "--pattern",
                        help="target pattern of SAFE directory")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    pattern = args.pattern
    with_overwrite = args.with_overwrite
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    do_parallel(indir, pattern, batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_proc_safes_all_in_one starting...")
        begin_time = datetime.now()
        main()
        logger.info("mpi_proc_safes_all_in_one all done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
