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
import os
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import gen_gray_thumbnail
from awards.common.const import R10M
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
PATTERN = ".tif"


def _gen_gray_thumb_for_files(files, outdir, with_overwrite):
    cnt = len(files)
    i = 0
    for file in files:
        i += 1
        filename = file_util.get_filename_in_path(file)
        # sub_outdir = s2_file_util.ImgFileUtil.get_s2_filename_prefix(filename)
        # file_util.mkdir(sub_outdir)
        # outfile = sub_outdir + "/" + filename.replace(".tif", ".thumb.jpg")
        outfile = outdir + "/" + filename.replace(".tif", ".thumb.jpg")
        logger.info("rank: %s/%s, %s/%s, outfile: %s" % (rank, rank_size, i, cnt, outfile))
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile exist, skipping: %s" % outfile)
            continue
        gen_gray_thumbnail.do(file, outfile)


def run_batch(dirs, pattern, outdir, with_overwrite=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
        r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
        files = file_util.list_files_in_pattern(r10m_outdir, pattern)
        _gen_gray_thumb_for_files(files, outdir, with_overwrite)


def do_parallel(dirs, pattern, outdir, with_overwrite=False):
    total_cnt = len(dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, pattern, outdir, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir_list",
                        nargs='+',
                        required=True,
                        help="input dirs list of SAFE directory")
    parser.add_argument("-p",
                        "--pattern",
                        required=False,
                        help="input prob tif patten in unix style, default: .tif")
    parser.add_argument("-o",
                        "--outdir",
                        required=False,
                        help="outdir of thumbnails, default: $indir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_list = args.indir_list
    pattern = args.pattern
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    if pattern is None:
        pattern = PATTERN

    do_parallel(indir_list, pattern, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_gray_thumbnail_in_safes starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_gray_thumbnail_in_safes all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
