#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
#

import argparse
import logging
import sys

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import func
from awards.util import file_util, morph_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(indir, outdir, n_pixel, with_overwrite=False):
    infiles = file_util.list_files(indir, ".tif", recursive=False)
    total_cnt = len(infiles)  # number of batches
    cur_files = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, infiles)
    cnt = len(cur_files)
    i = 0
    for infile in cur_files:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, infile))
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"

        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile ({outfile}) exists, skip...")
            return
        func.mkdir_for_file(outfile)
        logger.info("infile: %s, n_pixel: %s, outfile: %s" % (infile, n_pixel, outfile))
        morph_util.dilate(infile, outfile, kernel=np.ones((n_pixel, n_pixel), np.uint8))


def main():
    parser = argparse.ArgumentParser(description="erode operation for tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input file")
    parser.add_argument("-n",
                        "--n_pixel",
                        required=False,
                        type=int,
                        default=5,
                        help="number of pixels to erode")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    n_pixel = args.n_pixel

    do(indir, outdir, n_pixel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
