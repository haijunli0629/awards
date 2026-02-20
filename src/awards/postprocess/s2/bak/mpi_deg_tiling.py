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

from awards.common import const
from awards.postprocess.s2.bak import mpi_deg_tiling_comp_impl_v1
from awards.util import args_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def _gen_tile_dict(incsv):
    df = pd.read_csv(incsv)
    tile_dict = df.groupby('deg_tile')['utm_tile'].apply(list).to_dict()
    return tile_dict


def do_parallel(csv_file, base_indir, base_outdir, composite_rule, deg_tile, band_list, indir_shps,
                with_overwrite=False):
    tile_dict = _gen_tile_dict(csv_file)
    # run_batch(deg_tile, indir, outdir, composite_rule, band_list, indir_shps, tile_dict, with_overwrite)
    deg_tile = deg_tile.upper()
    outdir = "%s/%s/%s" % (base_outdir, deg_tile, composite_rule)
    utm_tiles = tile_dict[deg_tile]
    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    success = mpi_deg_tiling_comp_impl_v1.do(base_indir, base_outdir, deg_tile, deg_tile_shp, utm_tiles, band_list,
                                             composite_rule, with_overwrite)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, success)
    mpi_util.gather_and_touch(send_obj, ROOT, outdir, const.SUFFIX_TILING_SUCCESS)


def main():
    parser = argparse.ArgumentParser(description="MPI - tiling to degree tile for all bands")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and utm tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for degree tile shapefiles used to clip tif")
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    deg_tile = args.deg_tile
    band_list = args.band_list
    indir_shps = args.indir_shps
    rule = args.rule
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar

    if rule is None:
        rule = "1m.10m"
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)
    do_parallel(csv_file, indir, outdir, rule, deg_tile, band_list, indir_shps, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_deg_tiling starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_deg_tiling all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)
