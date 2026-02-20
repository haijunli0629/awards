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

from awards.s2.ard.one_safe import nbar_qa
from awards.util import args_util, mpi_util

logger = logging.getLogger(__name__)
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def run_batch(dirs, base_indir, base_outdir, with_overwrite=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        out_safedir = safe_dir.replace(base_indir, base_outdir)
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s, out_safedir: %s" %
                    (rank, i, cnt, safe_dir, with_overwrite, out_safedir))
        try:
            nbar_qa.do(safe_dir, out_safedir, with_overwrite=with_overwrite)
        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(dirs, base_indir, base_outdir, with_overwrite=False):
    total_cnt = len(dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, base_indir, base_outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for NBAR and qa")
    parser.add_argument("-i",
                        "--indirs",
			            nargs="+",
                        required=True,
                        help="input dirs of SAFE directory")
    parser.add_argument("-base_in",
                        "--base_indir",
                        required=True,
                        help="base input dir of safe directories")
    parser.add_argument("-base_out",
                        "--base_outdir",
                        required=True,
                        help="base output dir of safe directories")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indirs = args.indirs
    base_indir = args.base_indir
    base_outdir = args.base_outdir
    with_overwrite = args.with_overwrite

    do_parallel(indirs, base_indir, base_outdir, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_safes_nbar_qa starting...")
        main()
        logger.info("mpi_safes_nbar_qa done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
