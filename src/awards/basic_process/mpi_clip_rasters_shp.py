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

from awards.basic_process import clip_by_shp_cutline
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(rasters, outdir, shp, with_overwrite=False):
    cnt = len(rasters)
    i = 0
    for infile in rasters:
        i += 1
        logger.info("rank: %s, %s/%s, clip by shp: %s" % (rank, i, cnt, shp))
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"
        clip_by_shp_cutline.do(infile, shp, outfile, with_overwrite)


def do_parallel(indir, outdir, shapefile, with_overwrite=False):
    rasters = file_util.list_files(indir, ".tif", recursive=False)

    total_cnt = len(rasters)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(rasters)
    arr_cur_rasters = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur_rasters, outdir, shapefile, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip tif files by shapefile, cropToCutline")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-s",
                        "--shapefile",
                        required=True,
                        help="shapefile")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    shapefile = args.shapefile
    with_overwrite = args.with_overwrite

    file_util.mkdir(outdir)

    do_parallel(indir, outdir, shapefile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_rasters_shp starting...")
        begin_time = datetime.now()

        main()

        logger.info("mpi_clip_rasters_shp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
