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
from awards.s2.preprocess import mpi_proc_safes_delete
from awards.s2.preprocess.one_safe import nbar_with_mask
from awards.util import args_util, file_util, mpi_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def run_batch(dirs, with_overwrite=False, with_delete=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        try:
            nbar_with_mask.do(safe_dir, with_overwrite=with_overwrite)
            valid = nbar_with_mask.validate_nbar_msked(safe_dir)
            if not valid:
                raise ValueError(f"invalid tiff found and removed in safe: {safe_dir}, skip delete_for_one_safe...")
            if with_delete:
               mpi_proc_safes_delete.delete_for_one_safe(safe_dir)
        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(dirs, with_overwrite=False, with_delete=False):
    total_cnt = len(dirs)  # number of batches
    if total_cnt == 0:
        logger.warning("no SAFE directories found, skip.")
        return
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, with_overwrite, with_delete)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for NBAR with mask output")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dirs of SAFE directory")
    parser.add_argument("-p",
                        "--pattern",
                        help="target pattern of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_delete(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    pattern = args.pattern
    with_overwrite = args.with_overwrite
    with_delete = args.with_delete

    dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=False)
    tgt_dirs = []
    if pattern is not None:
        for adir in dirs:
            if pattern in adir:
                tgt_dirs.append(adir)
    else:
        tgt_dirs = dirs

    do_parallel(tgt_dirs, with_overwrite, with_delete)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("starting...")

        main()
        
        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
