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

from awards.basic_process import clip_by_shp
from awards.util import args_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = "prob.10m.tif"


def run_batch(infile, tiles, indir_shps, shp_suffix, outdir, with_overwrite=False):
    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        deg_shp = "%s/%s%s" % (indir_shps, tile, shp_suffix)
        outfile = "%s/%s.tif" % (outdir, tile)
        logger.info("rank: %s/%s, %s/%s, tile: %s, deg_shp: %s, outfile: %s" %
                    (rank, rank_size, i, cnt, tile, deg_shp, outfile))
        clip_by_shp.do(infile, deg_shp, outfile, with_overwrite)


def do_parallel(infile, tiles, indir_shps, shp_suffix, outdir, with_overwrite):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(infile, cur_tiles, indir_shps, shp_suffix, outdir, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip raster by degree tiles shapefiles")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input raster file")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-shp_suffix",
                        "--shp_suffix",
                        required=False,
                        default=".shp",
                        help="shp file suffix")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for degree tile shapefiles used to clip tif")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    indir_shps = args.indir_shps
    shp_suffix = args.shp_suffix
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(infile, tiles_list, indir_shps, shp_suffix, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_raster_by_deg_shp starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_clip_raster_by_deg_shp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
