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
from awards.common import const
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(indir, files, with_flag):
    # find flags
    flags = file_util.list_files(indir, const.SUFFIX_VALID_SUCCESS, recursive=False)
    if len(flags) > 0:
        logger.warning(f"found flag: {flags}, skip.")
        return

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
    gather_and_log(send_obj, ROOT, indir, with_flag)


def gather_and_log(send_obj, root, indir, with_flag=False):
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

        # find flags
        flags = file_util.list_files(indir, const.SUFFIX_VALID_SUCCESS, recursive=False)
        cnt = len(all_list)
        if cnt > 0:
            logger.error("summary, invalid tiff cnt: %s, remove flags if exist: %s" % (cnt, flags))
            for flag in flags:
                file_util.rmdir(flag)
            for file in all_list:
                logger.error("summary, invalid tiff: %s" % file)
        else:
            if len(flags) == 0:
                if with_flag:
                    logger.info("summary, all valid but no flags found, indir: %s, create a flag" % indir)
                    file_util.touch_file_with_timestamp(indir, const.SUFFIX_VALID_SUCCESS)
            else:
                logger.info("summary, all valid, indir: %s, flags: %s" % (indir, flags))


def do_parallel(indir, suffix=".tif", pattern=".tif", with_recursive=False, with_flag=False):
    tmp_files = file_util.list_files(root=indir, suffix=suffix, recursive=with_recursive)
    files = []
    if pattern != ".tif":
        for a_file in tmp_files:
            filename = file_util.get_filename_in_path(a_file)
            if pattern in filename:
                files.append(a_file)
    else:
        files = tmp_files
    total_cnt = len(files)  # number of batches
    logger.info(f"total_cnt: {total_cnt}, indir: {indir}, suffix: {suffix}, pattern: {pattern}, recursive: {with_recursive}")
    if total_cnt == 0:
        raise ValueError(f"no files found indir ({indir}) with suffix ({suffix}) and pattern ({pattern}), "
                         f"recursive: {with_recursive})")
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_files = np.asarray(files)
    arr_cur = arr_files[batch_idx_in_rank]
    run_batch(indir, arr_cur, with_flag)


def main():
    parser = argparse.ArgumentParser(description="MPI - check validity for tiff files in directory")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir containing tiff files")
    parser.add_argument("-suffix",
                        "--suffix",
                        nargs='?',
                        required=False,
                        default=".tif",
                        help="input file suffix")
    parser.add_argument("-pattern",
                        "--pattern",
                        nargs='?',
                        required=False,
                        default="",
                        help="input file pattern")
    parser.add_argument("--with-recursive",
                        dest="with_recursive",
                        action='store_true',
                        help="whether to use recursive, default is False")
    parser.add_argument("--with-flag",
                        dest="with_flag",
                        action='store_true',
                        help="whether to use recursive, default is False")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    with_recursive = args.with_recursive
    with_flag = args.with_flag
    suffix = args.suffix
    pattern = args.pattern

    if suffix is None or suffix == "":
        suffix = ".tif"

    if pattern is None or pattern == "":
        pattern = ".tif"

    do_parallel(indir, suffix, pattern, with_recursive, with_flag)


if __name__ == '__main__':
    try:
        logger.info("mpi_validate_tiff_indir starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_validate_tiff_indir all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)

