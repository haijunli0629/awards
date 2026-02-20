#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import logging
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal_array

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import SumComposite
from awards.util import args_util, comp_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def add_args_parser():
    parser = argparse.ArgumentParser(description="count observation composite")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        help="year")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="S2 tile")
    parser.add_argument('-nodata_list',
                        '--nodata_list',
                        nargs='+',
                        type=int,
                        help='nodata_list',
                        required=False)
    parser.add_argument("-start_month",
                        "--start_month",
                        type=int,
                        required=True,
                        help="start month used for statistics")
    parser.add_argument("-end_month",
                        "--end_month",
                        type=int,
                        required=True,
                        help="end month used for statistics")
    parser.add_argument("-suffix",
                        "--suffix",
                        required=True,
                        help="suffix for input tif, eg: AllObs.tif")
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
    args_util.add_arg_for_overwrite(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    nodata_list = args.nodata_list
    year = args.year
    tile = args.tile
    start_month = args.start_month
    end_month = args.end_month
    suffix = args.suffix
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    outfile = f"{indir}/{tile}.CF_1_Month.10m.{year}.{start_month:02d}_{end_month:02d}.{suffix}"
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip.")
        return

    if nodata_list is None:
        nodata_list = [const.UInt8_NoData]

    comp_freq = comp_util.get_composite_frequency_by_str("1y")
    composite = SumComposite(comp_freq, invalid_data=nodata_list)

    files = []
    for month in range(start_month, end_month + 1):
        tgt_file = f"{indir}/{tile}.CF_1_Month.10m.{year}.{month:02d}.{suffix}"
        files.append(tgt_file)

    img_space = ImgSpace(Satellite.S2, files)
    _mpi_band._core_do(img_space, outfile,
                       meta_idx_out_tif=None,
                       batch_size_in_height=batch_size_in_height,
                       batch_size_in_width=batch_size_in_width,
                       composite=composite,
                       with_meta=False,
                       out_nodata=const.Int16_NoData,
                       gdal_dtype=gdal_array.gdal.GDT_Int16)


if __name__ == '__main__':
    """ count all observations during time window in a year"""
    try:
        begin_time = datetime.now()
        logger.info("all_obs_stat_yearly starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("all_obs_stat_yearly done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
