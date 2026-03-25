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

from awards.common import const, yml_logging
from awards.metrics.s2 import metrics_all
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def add_args_parser():
    parser = argparse.ArgumentParser(description="across multiple years")
    parser.add_argument('-i',
                        '--indir',
                        help='base input dir without the year number as subdir, e.g., C30.med.geo.deg',
                        required=True)
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument('-vi',
                        '--vi_band',
                        help='vi band used for ranking',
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
    parser.add_argument('-start_year_nth',
                        '--start_year_nth',
                        required=True,
                        help="the start year and nth of frequency to composite, e.g., 2021.27")
    parser.add_argument('-end_year_nth',
                        '--end_year_nth',
                        required=True,
                        help="the end year and nth of frequency to composite, e.g., 2022.27")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir without the year number as subdir, e.g., C30.med.geo.deg.fill")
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
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    deg_tile = args.deg_tile
    vi_band = args.vi_band
    nodata = args.nodata
    start_year_nth = args.start_year_nth
    end_year_nth = args.end_year_nth
    frequency = args.frequency
    outdir = args.outdir
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    band_list = args.band_list
    with_nbar = args.with_nbar
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = const.Int16_NoData

    logger.info(
        f"start_year_nth: {start_year_nth}, end_year_nth: {end_year_nth}, bands: {band_list}, vi: {vi_band}")

    metrics_all.do(indir, deg_tile, band_list, vi_band, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    """
    1. calculate metrics of a band given specific starting and ending composite intervals (across years) 
    2. calculate metrics of a band given specific starting and ending composite intervals (across years), 
    based on VI ranking 
    
    # only single year for now. 2023/03/23
    """
    try:
        begin_time = datetime.now()
        logger.info("starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("done, running_time: %s" % running_time)
        sys.exit()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
