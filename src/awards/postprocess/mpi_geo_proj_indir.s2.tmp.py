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

from awards.basic_process import geo_proj
from awards.common import const
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

GEOG_RES_10M=0.0001 # 10m
GEOG_RES_20M=0.0002 # 10m


def set_output_res(outfile: str):
    # 10SDJ.CF_10_Day.10m.2021.33.NBAR_B8A.tif
    # 10SDJ.CF_10_Day.10m.2021.29.MetaDoy-NBAR_B11.tif
    for sr in const.S2_SR_LIST_20m:
        if outfile.endswith(f"{sr}.tif"):
            outfile = outfile.replace(".tif", ".20m.tif")
            return GEOG_RES_20M, outfile
    return GEOG_RES_10M, outfile


def run_batch(files, outdir, with_overwrite=False):
    cnt = len(files)
    i = 0
    for file in files:
        i += 1
        logger.info("rank: %s, %s/%s, reproject for file: %s" % (rank, i, cnt, file))
        filename = file_util.get_filename_in_path(file)
        outfile = "%s/%s" % (outdir, filename)
        resolution, outfile = set_output_res(outfile)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip. ", outfile)
            continue
        else:
            geo_proj.do(file, resolution, outfile)


def do_parallel(indir, suffix, outdir, with_overwrite):
    if suffix is None:
        files = file_util.list_files(indir, suffix=".tif", recursive=False)
    else:
        files = file_util.list_files(indir, suffix=suffix, recursive=False)

    total_cnt = len(files)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(files)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - MPI - conver to geographic project")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="suffix for candidate files")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix = args.suffix
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do_parallel(indir, suffix, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_geo_proj_indir.s2.tmp starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_geo_proj_indir.s2.tmp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")        
    except Exception as e:
        logger.exception(e)
        exit(-1)
