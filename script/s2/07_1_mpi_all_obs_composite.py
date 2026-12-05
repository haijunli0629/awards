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

from awards.common import const, yml_logging
from awards.composite.core.strategy import CntComposite
from awards.composite.s2 import mpi_band
from awards.util import args_util, comp_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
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
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-nodata_list',
                        '--nodata_list',
                        nargs='+',
                        type=int,
                        help='nodata_list',
                        required=False)
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-n',
                        '--nth_of_frequencies',
                        nargs='+',
                        type=int,
                        help="the nth list of frequency to composite, if not provided, we'll composite for all "
                             "intervals calculated from frequency",
                        required=False)
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output directory")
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
    parser.add_argument("-m",
                        "--months",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target months list to find candidate files")
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    nodata_list = args.nodata_list
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    months = args.months

    file_util.mkdir(outdir)

    if nodata_list is None:
        nodata_list = [const.UInt8_NoData]

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = CntComposite(comp_freq, invalid_data=nodata_list)
    mpi_band.process_single_band(indir, resolution,
                                 band_name=const.STR_CLD,
                                 out_band_name="AllObs",
                                 composite=composite,
                                 outdir=outdir,
                                 nth_of_frequencies=nth_of_frequencies,
                                 batch_size_in_height=batch_size_in_height,
                                 batch_size_in_width=batch_size_in_width,
                                 with_overwrite=with_overwrite,
                                 is_first_band=True,
                                 with_meta=False,
                                 months=months,
                                 out_nodata=const.UInt8_NoData)


if __name__ == '__main__':
    """ count all observations including cloudy pixel by using CLOUD MASK file"""
    try:
        begin_time = datetime.now()
        logger.info("starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("done, running_time: %s" % running_time)
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort(1)
        sys.exit(-1)
