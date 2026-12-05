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
from awards.postprocess.s2 import mpi_linear_gap_fill
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def add_args_parser():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation in MPI")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-y',
                        '--year',
                        help="target year to process",
                        required=True)
    parser.add_argument('-nd',
                        '--nodata',
                        nargs='+',
                        type=int,
                        help='nodata',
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
    args_util.add_arg_for_individual_meta(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    nodata = args.nodata
    year = args.year
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    with_individual_meta = args.with_individual_meta
    out_count_of_files = args.out_count_of_files

    logger.info(f"only interpolation for nth_of_frequencies: {nth_of_frequencies}")

    if file_util.exists(outdir):
        files = file_util.list_files(outdir, suffix=".tif", recursive=False)
        total_cnt_out = len(files)  # number of batches
        if not with_overwrite and total_cnt_out == out_count_of_files and out_count_of_files != 0:
            logger.warning(f"not overwrite and total_cnt_out == out_cnt_files ({total_cnt_out}), "
                           f"all should have done, exit.")
            return

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = [const.Int16_NoData] if with_nbar else [const.Zero]
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)
    mpi_linear_gap_fill.do(indir, resolution, band_list, year, nodata, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


if __name__ == '__main__':
    """ gap fill by linear interpolation """
    try:
        begin_time = datetime.now()
        logger.info("starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("done, running_time: %s" % running_time)

    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
