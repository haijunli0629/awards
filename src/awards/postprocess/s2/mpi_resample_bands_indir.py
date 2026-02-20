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
import shutil
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import resample
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(files, outdir, resolution, method, suffix, out_suffix, nodata=None, with_overwrite=False):
    cnt = len(files)
    i = 0
    for file in files:
        i += 1
        logger.info("rank: %s, %s/%s, reproject for file: %s" % (rank, i, cnt, file))
        filename = file_util.get_filename_in_path(file)
        out_filename = filename.replace(suffix, out_suffix)
        outfile = f"{outdir}/{out_filename}"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip. ", outfile)
            continue
        else:
            resample.do(file, resolution, outfile, method, with_overwrite, nodata)


def do_parallel(indir, outdir, resolution, method, band_list, suffix, out_suffix, nodata, with_overwrite=False):
    files = []
    for band in band_list:
        cur_files = file_util.list_files(indir, suffix=f"{band}{suffix}", recursive=False)
        if len(cur_files) <= 0:
            logger.warning(f"no files found in dir {indir} with suffix: {band}{suffix}")
        files.append(cur_files)

    all_files = list(itertools.chain.from_iterable(files))
    total_cnt = len(all_files)  # number of batches
    if total_cnt == 0:
        logger.warning(f"no tif files found with suffix ({suffix}), exit")
        return
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(all_files)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, outdir, resolution, method, suffix, out_suffix, nodata, with_overwrite)


def do_parallel_csv(indir, outdir, band_list, with_overwrite=False):
    files = []
    suffix = ".20m.csv"
    out_suffix = ".csv"
    for band in band_list:
        cur_files = file_util.list_files(indir, suffix=f"{band}{suffix}", recursive=False)
        if len(cur_files) <= 0:
            logger.warning(f"no csv files found in dir {indir} with suffix: {band}{suffix}")
        files.append(cur_files)

    all_files = list(itertools.chain.from_iterable(files))
    total_cnt = len(all_files)  # number of batches
    if total_cnt == 0:
        logger.warning(f"no csv files with suffix ({suffix}) found, exit")
        return
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(all_files)
    arr_cur = arr_tiles[batch_idx_in_rank]
    cnt = len(arr_cur)
    i = 0
    for file in arr_cur:
        i += 1
        logger.info("rank: %s, %s/%s, reproject for file: %s" % (rank, i, cnt, file))
        filename = file_util.get_filename_in_path(file)
        out_filename = filename.replace(suffix, out_suffix)
        outfile = f"{outdir}/{out_filename}"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip. ", outfile)
            continue
        else:
            shutil.move(file, outfile)


def main():
    parser = argparse.ArgumentParser(description="MPI - resample band list in dir")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="target resolution")
    parser.add_argument("-m",
                        "--method",
                        required=False,
                        default='nearest',
                        help="resample method")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        default=".tif",
                        help="suffix for candidate files")
    parser.add_argument("-os",
                        "--out_suffix",
                        required=False,
                        default=".tif",
                        help="suffix for candidate files")
    parser.add_argument("-nodata",
                        "--nodata",
                        required=False,
                        help="no data value")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    resolution = args.resolution
    method = args.method
    suffix = args.suffix
    out_suffix = args.out_suffix
    band_list = args.band_list
    nodata = args.nodata
    with_nbar = args.with_nbar
    with_overwrite = args.with_overwrite

    band_list = args_util.determine_s2_band_list(band_list, with_nbar)

    do_parallel(indir, outdir, resolution, method, band_list, suffix, out_suffix, nodata, with_overwrite)

    do_parallel_csv(indir, outdir, band_list, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_resample_bands_indir starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_resample_bands_indir all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")        
    except Exception as e:
        logger.exception(e)
        exit(-1)
