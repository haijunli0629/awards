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

from awards.common import const, yml_logging
from awards.common.const import Satellite
from awards.composite.core.strategy import CompositeFrequency
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_obs_direct
from awards.util import args_util, file_util

yml_logging.setup_logging()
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
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="year")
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
                        help="composite rule, default: CF_1_Week")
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
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")
    parser.add_argument('-nd',
                        '--nodata_list',
                        nargs='+',
                        type=int,
                        help='nodata_list',
                        required=False)
    parser.add_argument('-n',
                        '--nth_of_frequencies',
                        nargs='+',
                        type=int,
                        help="the nth list of frequency to composite, if not provided, we'll composite for all "
                             "intervals calculated from frequency",
                        required=False)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resampling resolution (nearest method)")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_str_list(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    year = args.year
    deg_tile = args.deg_tile
    band_str_list = args.band_str_list
    indir_shps = args.indir_shps
    rule = args.rule
    with_overwrite = args.with_overwrite
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    out_count_of_files = args.out_count_of_files
    nodata_list = args.nodata_list
    nth_of_frequencies = args.nth_of_frequencies
    resolution = args.resolution

    if rule is None:
        rule = CompositeFrequency.CF_1_Week.name

    if band_str_list is None:
        raise ValueError(f"band_str_list should be in [{const.STR_ALL_OBS}, {const.STR_VALID_OBS}], "
                         f"band_str_list: {band_str_list}")

    if nth_of_frequencies is not None:
        logger.warning(f"only process nth_of_frequencies: {nth_of_frequencies}")

    if nodata_list is None:
        nodata_list = [const.UInt8_NoData]

    direct_outdir = f"{outdir}/{deg_tile}/{rule}"
    total_cnt_out = None
    if rank == ROOT:
        if file_util.exists(direct_outdir):
            files = file_util.list_files(direct_outdir, suffix=".tif", recursive=False)
            total_cnt_out = len(files)  # number of batches
    total_cnt_out = comm.bcast(total_cnt_out, root=ROOT)

    if not with_overwrite and out_count_of_files > 0 and total_cnt_out == out_count_of_files:
        logger.warning(f"not overwrite and total_cnt_out == out_cnt_of_files ({total_cnt_out}), "
                       f"all should have done, exit.")
        return

    _mpi_a_deg_tiling_obs_direct.do_parallel(Satellite.S2, year, csv_file, indir, outdir, rule, deg_tile,
                                             band_str_list, indir_shps, resolution=resolution,
                                             nodata=nodata_list, nth_of_frequencies=nth_of_frequencies,
                                             with_overwrite=with_overwrite,
                                             batch_size_in_height=batch_size_in_height,
                                             batch_size_in_width=batch_size_in_width)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()

        logger.info("done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
