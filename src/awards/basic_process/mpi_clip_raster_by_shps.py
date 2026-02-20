#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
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

from awards.basic_process import clip_by_shp
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(shps, tif, base_outdir, out_suffix=".tif", with_overwrite=False):
    cnt = len(shps)
    i = 0
    for shp in shps:
        i += 1
        logger.info("rank: %s, %s/%s, clip by shp: %s" % (rank, i, cnt, shp))
        shp_name = file_util.get_filename_in_path(shp).replace(".shp", "")
        outdir = f"{base_outdir}"
        file_util.mkdir(outdir)
        logger.info(f"clip by shp: {shp}, tif: {tif}")
        outfile = f"{outdir}/{shp_name}{out_suffix}"
        clip_by_shp.do(tif, shp, outfile, with_overwrite)


def do_parallel(shp_dir, shp_prefix, tif, base_outdir, out_suffix, with_overwrite=False):
    shps = file_util.list_files_of(shp_dir, prefix=shp_prefix, suffix=".shp", recursive=False)

    total_cnt = len(shps)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(shps)
    arr_cur_shps = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur_shps, tif, base_outdir, out_suffix, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: clip raster by shps")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input raster file")
    parser.add_argument("-shps",
                        "--indir_shps",
                        required=True,
                        help="input dir for shapefiles")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-shp_prefix",
                        "--shp_prefix",
                        required=False,
                        default="",
                        help="shp file prefix")
    parser.add_argument("-out_suffix",
                        "--out_suffix",
                        required=False,
                        default=".tif",
                        help="output file suffix")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    indir_shps = args.indir_shps
    outdir = args.outdir
    out_suffix = args.out_suffix
    shp_prefix = args.shp_prefix
    with_overwrite = args.with_overwrite

    do_parallel(indir_shps, shp_prefix, infile, outdir, out_suffix, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_raster_by_shps starting...")
        begin_time = datetime.now()

        main()

        logger.info("mpi_clip_raster_by_shps all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
