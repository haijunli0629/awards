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

from awards.common import const
from awards.postprocess.core import region_crop_mask
from awards.util import args_util, file_util, mpi_util

SUFFIX = ".prob.10m.tif"

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(indir, tiles, suffix, indir_region_mask, indir_crop_mask, region_ids,
              outdir, out_gdtype, with_overwrite=False):
    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, tile))
        region_mask = "%s/%s.tif" % (indir_region_mask, tile)
        crop_mask = "%s/%s.tif" % (indir_crop_mask, tile)
        infile = "%s/%s%s" % (indir, tile, suffix)
        infilename = file_util.get_filename_in_path(infile)
        outfile = "%s/%s" % (outdir, infilename)
        region_crop_mask.do(infile, region_mask, crop_mask, region_ids, outfile, out_gdtype, with_overwrite)


def do_parallel(indir, tiles, suffix, indir_region_mask, indir_crop_mask, region_ids, outdir, out_gdtype, with_overwrite):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(indir, cur_tiles, suffix, indir_region_mask, indir_crop_mask, region_ids, outdir,
              out_gdtype, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: apply regional cropland mask on raster by region id list")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="input prob tif suffix, default: prob.10m.tif")
    parser.add_argument("-indir_region_mask",
                        "--indir_region_mask",
                        required=True,
                        help="region (province/city) grids mask")
    parser.add_argument("-indir_crop_mask",
                        "--indir_crop_mask",
                        required=True,
                        help="cropland grids mask")
    parser.add_argument("-region_ids",
                        "--region_ids",
                        nargs='+',
                        type=int,
                        required=True,
                        help="region IDs in region mask that should be masked out by cropland mask")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    parser.add_argument("-ot",
                        "--out_dtype",
                        required=False,
                        help="outfile dtype, default: Byte")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    suffix = args.suffix
    indir_region_mask = args.indir_region_mask
    indir_crop_mask = args.indir_crop_mask
    region_ids = args.region_ids
    outdir = args.outdir
    out_dtype = args.out_dtype
    with_overwrite = args.with_overwrite
    if out_dtype is None:
        out_dtype = const.GDT_Byte
    if suffix is None:
        suffix = SUFFIX

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, tiles_list, suffix, indir_region_mask, indir_crop_mask, region_ids,
                outdir, out_dtype, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_region_indir_crop_mask starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_region_indir_crop_mask all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
