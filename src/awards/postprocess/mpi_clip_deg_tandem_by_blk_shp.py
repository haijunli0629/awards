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

from awards.common import const
from awards.postprocess.s2.mpi_clip_deg_by_blk_shp import _gen_tile_dict, clip_by_blk_for_band
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(blk_ids, base_indir, base_outdir, blk_id_dict, indir_shps, shp_prefix="",
              shp_suffix="", out_prefix="", with_overwrite=False, res="10m"):
    cnt = len(blk_ids)
    i = 0

    for blk_id in blk_ids:
        blk_id = blk_id.upper()
        i += 1
        blk_shp = "%s/%s%s%s" % (indir_shps, shp_prefix, blk_id, shp_suffix)
        outdir = "%s/%s" % (base_outdir, blk_id)
        file_util.mkdir(outdir)
 
        if not file_util.exists(blk_shp):
            raise ValueError(f"blk shp does not exist: {blk_shp}")

        logger.info("rank: %s, %s/%s, blk: %s, shp: %s" % (rank, i, cnt, blk_id, blk_shp))
        tiles = blk_id_dict[blk_id]

        if res == "10m":
            bandlist = const.TANDEM_BAND_LIST
        elif res == "30m":
            bandlist = const.TANDEM_BAND_30M_LIST
        else:
            raise ValueError(f"unknown resolution: {res}, supported: [10m, 30m]")
        for band in bandlist:
            clip_by_blk_for_band(blk_id, base_indir, base_outdir, out_prefix, tiles, "", band, blk_shp,
                                 with_overwrite, start_idx_suffix=1)


def do_parallel(csv_file, indir, outdir, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix, with_overwrite=False,
                res="10m"):
    total_cnt = len(blk_ids)  # number of batches
    arr_blk_ids_cur = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, np.asarray(blk_ids))
    blk_id_dict = _gen_tile_dict(csv_file)
    run_batch(arr_blk_ids_cur, indir, outdir, blk_id_dict, indir_shps,
              shp_prefix, shp_suffix, out_prefix, with_overwrite,res)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and block ids")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-blk_ids",
                        "--blk_ids",
                        nargs='+',
                        required=True,
                        help="degree tile names, for example: n46e126")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for block shapefiles used to clip tif")
    parser.add_argument("-shp_prefix",
                        "--shp_prefix",
                        required=False,
                        default="",
                        help="shp file prefix")
    parser.add_argument("-shp_suffix",
                        "--shp_suffix",
                        required=True,
                        help="shp file suffix")
    parser.add_argument("-out_prefix",
                        "--out_prefix",
                        required=False,
                        default="",
                        help="output file prefix")
    parser.add_argument("-r",
                        "--res",
                        required=False,
                        default="10m",
                        help="resolution")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    blk_ids = args.blk_ids
    with_overwrite = args.with_overwrite
    indir_shps = args.indir_shps
    shp_suffix = args.shp_suffix
    shp_prefix = args.shp_prefix
    out_prefix = args.out_prefix
    res = args.res

    do_parallel(csv_file, indir, outdir, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix,
                with_overwrite, res)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_deg_tandem_by_blk_shp starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_clip_deg_tandem_by_blk_shp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")    
    except Exception as e:
        logger.exception(e)
        exit(-1)
