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
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import geo_proj_shp_ext
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(files, outdir, resolution, deg_tile_shp, with_overwrite=False):
    cnt = len(files)
    i = 0
    for file in files:
        i += 1
        logger.info("rank: %s, %s/%s, reproject for file: %s" % (rank, i, cnt, file))
        filename = file_util.get_filename_in_path(file)
        outfile = "%s/%s" % (outdir, filename)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip. ", outfile)
            continue
        else:
            geo_proj_shp_ext.do(file, resolution, deg_tile_shp, outfile)


def do_parallel(utm_tile, indir, indir_shps, csv_file, suffix, outdir, resolution, out_count_of_files=0, with_overwrite=False):
    if suffix is None:
        infiles = file_util.list_files(indir, suffix=".tif", recursive=False)
        outfiles = file_util.list_files(outdir, suffix=".tif", recursive=False)
    else:
        infiles = file_util.list_files(indir, suffix=suffix, recursive=False)
        outfiles = file_util.list_files(outdir, suffix=suffix, recursive=False)

    total_cnt = len(infiles)  # number of batches
    total_cnt_out = len(outfiles)  # number of batches

    if not with_overwrite and total_cnt_out == out_count_of_files:
        logger.warning(f"not overwrite and total_cnt_out == out_count_of_files ({total_cnt_out}), "
                       f"all should have done, exit.")
        return

    df = pd.read_csv(csv_file)
    deg_tile = df[df['utm_tile'] == utm_tile]['deg_tile']
    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    logger.info(f"utm: {utm_tile}, deg: {deg_tile}, shp: {deg_tile_shp}")
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(infiles)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, outdir, resolution, deg_tile_shp, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - MPI - conver to geographic project")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and utm tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-t",
                        "--utm_tile",
                        required=True,
                        help="utm tile")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="suffix for candidate files")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for degree tile shapefiles used to provide the extent for re-projection")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    utm_tile = args.utm_tile
    indir_shps = args.indir_shps
    suffix = args.suffix
    outdir = args.outdir
    resolution = args.resolution
    out_count_of_files = args.out_count_of_files
    with_overwrite = args.with_overwrite

    do_parallel(utm_tile, indir, indir_shps, csv_file, suffix, outdir, resolution, out_count_of_files, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_geo_proj_shp_ext_indir starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_geo_proj_shp_ext_indir all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")        
    except Exception as e:
        logger.exception(e)
        exit(-1)
