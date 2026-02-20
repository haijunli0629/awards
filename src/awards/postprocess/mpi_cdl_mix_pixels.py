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

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = "prob.10m.tif"


def run_batch(indir_cdl, indir_npix_corn, indir_npix_soy, tiles, outdir, with_overwrite=False):
    cnt = len(tiles)
    for i, tile in enumerate(tiles, start=1):
        cdl = f"{indir_cdl}/{tile}.tif"
        npix_corn = f"{indir_npix_corn}/{tile}.30m.npix.tif"
        npix_soy = f"{indir_npix_soy}/{tile}.30m.npix.tif"
        outfile = "%s/%s.tif" % (outdir, tile)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exist, skip: {outfile}")

        logger.info("rank: %s/%s, %s/%s, tile: %s, outfile: %s" % (rank, rank_size, i, cnt, tile, outfile))

        df = pd.DataFrame()
        df['cdl'] = gdal_func.readFile2Arr1d(cdl)
        df['npix_corn'] = gdal_func.readFile2Arr1d(npix_corn)
        df['npix_soy'] = gdal_func.readFile2Arr1d(npix_soy)

        df['clz'] = df['cdl']
        df.loc[(df['cdl'] == 1) & (df['npix_corn'] == 9) & (df['npix_soy'] == 0), 'clz'] = 1  # pure corn
        df.loc[(df['cdl'] == 2) & (df['npix_corn'] == 0) & (df['npix_soy'] == 9), 'clz'] = 2  # pure soy
        df.loc[(df['cdl'] == 1) & (df['npix_corn'] > 0) & (df['npix_corn'] < 9), 'clz'] = 12  # mixed corn
        df.loc[(df['cdl'] == 2) & (df['npix_soy'] > 0) & (df['npix_soy'] < 9), 'clz'] = 21  # mixed soy

        logger.info(f"write to outfile: {outfile}")
        arr1d = df['clz']
        gdal_func.writeArr2TifWithRefFile(reference_file=npix_corn, outfile=outfile, arr1d=arr1d, noData=255)


def do_parallel(indir_cdl, indir_npix_corn, indir_npix_soy, tiles, outdir, with_overwrite):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(indir_cdl, indir_npix_corn, indir_npix_soy, cur_tiles, outdir, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip raster by degree tiles shapefiles")
    parser.add_argument("-indir_cdl",
                        "--indir_cdl",
                        required=True,
                        help="input dir of CDL corn/soy tiles")
    parser.add_argument("-indir_npix_corn",
                        "--indir_npix_corn",
                        required=True,
                        help="input dir of corn_npix tiles")
    parser.add_argument("-indir_npix_soy",
                        "--indir_npix_soy",
                        required=True,
                        help="input  dir of soy_npix tiles")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_cdl = args.indir_cdl
    indir_npix_corn = args.indir_npix_corn
    indir_npix_soy = args.indir_npix_soy
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir_cdl, indir_npix_corn, indir_npix_soy, tiles_list, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_cdl_mix_pixels starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cdl_mix_pixels all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
