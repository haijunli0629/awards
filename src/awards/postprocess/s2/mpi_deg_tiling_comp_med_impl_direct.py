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

from awards.common.const import Satellite
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_med_impl_direct
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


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
                        required=True,
                        help="composite rule, eg: 1m.10m - 1 month in 10 meters")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")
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
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    out_count_of_files = args.out_count_of_files
    resolution = args.resolution

    tile_outdir = f"{outdir}/{deg_tile}/{rule}"
    if file_util.exists(tile_outdir):
        files = file_util.list_files(tile_outdir, suffix=".tif", recursive=False)
        total_cnt_out = len(files)  # number of batches
        if not with_overwrite and total_cnt_out == out_count_of_files and out_count_of_files != 0:
            logger.warning(f"not overwrite and total_cnt_out == out_cnt_files ({total_cnt_out}), "
                           f"all should have done, exit.")
            return

    band_list = args_util.determine_s2_band_list(band_list, with_nbar)

    _mpi_a_deg_tiling_comp_med_impl_direct.do_parallel(Satellite.S2, csv_file,
                                                       indir, outdir, rule, deg_tile,
                                                       band_list, indir_shps, resolution, with_overwrite,
                                                       batch_size_in_height, batch_size_in_width)


if __name__ == '__main__':
    try:
        logger.info("mpi_deg_tiling_comp_med_impl_direct starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_deg_tiling_comp_med_impl_direct all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)
