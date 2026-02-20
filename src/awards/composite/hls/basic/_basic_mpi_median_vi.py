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

from awards.common import const
from awards.composite.core.strategy import MedianComposite, MetaComposite
from awards.composite.hls.basic import _basic_mpi_band_basic_comp, _basic_mpi_band_meta_comp
from awards.util import args_util, comp_util

logger = logging.getLogger(__name__)


def do(base_indir, base_outdir, year, tile,
       band_str_list, nodata_list,
       frequency, nth_of_frequencies,
       batch_size_in_height=None,
       batch_size_in_width=None,
       vi_str=None,
       with_overwrite=False,
       with_skip_no_files_comp=False
       ):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    median_composite = MedianComposite(comp_freq, invalid_data=nodata_list)

    # calculate composite meta information output by a sample band
    # for a specific time window, the meta idx/doy should be the same across all bands
    # it's actually a simple Median-Composite with meta outputs
    logger.info("mpi_band_basic_comp from vi band: %s, by rule: %s" % (vi_str, median_composite))
    _basic_mpi_band_basic_comp.process_single_band(base_indir=base_indir,
                                                   base_outdir=base_outdir,
                                                   year=year,
                                                   tile=tile,
                                                   band_str=vi_str,
                                                   composite=median_composite,
                                                   nth_of_frequencies=nth_of_frequencies,
                                                   batch_size_in_height=batch_size_in_height,
                                                   batch_size_in_width=batch_size_in_width,
                                                   with_overwrite=with_overwrite,
                                                   is_first_band=True,
                                                   with_skip_no_files_comp=with_skip_no_files_comp)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    i = 0
    for band in band_str_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("_mpi_band_meta_comp for band: %s, by rule: %s" % (band, median_composite))
        if band == vi_str:
            logger.warning(f"_mpi_band_meta_comp, band ({band}) is the same as vi ({vi_str}), "
                           f"it should be processed already, skip.")
            continue
        _basic_mpi_band_meta_comp.process_single_band(base_indir=base_indir,
                                                      base_outdir=base_outdir,
                                                      year=year,
                                                      tile=tile,
                                                      band_str=band,
                                                      composite=meta_composite,
                                                      nth_of_frequencies=nth_of_frequencies,
                                                      batch_size_in_height=batch_size_in_height,
                                                      batch_size_in_width=batch_size_in_width,
                                                      with_overwrite=with_overwrite,
                                                      is_first_band=is_first_band,
                                                      with_skip_no_files_comp=with_skip_no_files_comp)


def add_args_parser():
    parser = argparse.ArgumentParser(description="count observation composite")
    parser.add_argument('-i',
                        '--base_indir',
                        help='base input dir',
                        required=True)
    parser.add_argument('-o',
                        '--base_outdir',
                        help='base output dir',
                        required=True)
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        help="which year to process, eg: 2021")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="UMT tile, eg: 21KWP")
    parser.add_argument('-nd',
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
    args_util.add_arg_for_band_str_list(parser)
    return parser


def main():
    parser = add_args_parser()
    parser.add_argument('-vi',
                        '--vi_band_str',
                        help='vi band used for median composite',
                        required=True)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    base_indir = args.base_indir
    base_outdir = args.base_outdir
    year = args.year
    tile = args.tile
    band_str_list = args.band_str_list
    vi_band_str = args.vi_band_str
    nodata_list = args.nodata_list
    frequency = args.frequency
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    if nth_of_frequencies is not None:
        logger.warning(f"only composite for nth_of_frequencies: {nth_of_frequencies} for frequency: {frequency}")

    if nodata_list is None:
        nodata_list = [const.HLS_NO_DATA]

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    do(base_indir, base_outdir, year, tile,
       band_str_list, nodata_list,
       frequency, nth_of_frequencies,
       batch_size_in_height=batch_size_in_height,
       batch_size_in_width=batch_size_in_width,
       vi_str=vi_band_str,
       with_overwrite=with_overwrite)


if __name__ == '__main__':
    """ median VI composite """
    try:
        begin_time = datetime.now()
        logger.info("_median_vi starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("core_median_vi done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
