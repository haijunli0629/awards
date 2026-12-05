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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import yml_logging
from awards.s2.preprocess.one_safe import nbar
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def do(safe_dir, batch_size_in_height, batch_size_in_width, with_overwrite=False):
    try:
        nbar.do(safe_dir, with_mpi=True,
                batch_size_in_height=batch_size_in_height,
                batch_size_in_width=batch_size_in_width,
                with_overwrite=with_overwrite)
    except Exception as exp:
        logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
        # contuinue processing, the error information should be retrieved after all SAFEs are done
        # raise exp


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for NBAR output")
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

    dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=False)
    tgt_dirs = []
    if pattern is not None:
        for adir in dirs:
            if pattern in adir:
                tgt_dirs.append(adir)
    else:
        tgt_dirs = dirs

    i = 0
    cnt = len(tgt_dirs)
    for safedir in tgt_dirs:
        i += 1
        logger.info("%s/%s, safedir: %s" % (i, cnt, safedir))
        # MPI for each SAFE, since the NBAR calculation is time-consuming
        do(safedir, batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("starting...")
        
        main()

        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort(1)
        sys.exit(-1)
