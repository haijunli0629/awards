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
from awards.composite.s2 import mpi_band_basic_comp, mpi_band_meta_comp
from awards.util import args_util, comp_util, file_util

logger = logging.getLogger(__name__)


def do(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
       batch_size_in_height=None, batch_size_in_width=None,
       vi=None, with_overwrite=False, with_simple_out_band=False, with_skip_no_files_comp=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    median_composite = MedianComposite(comp_freq, invalid_data=nodata_list)

    # calculate composite meta information output by a sample band
    # for a specific time window, the meta idx/doy should be the same across all bands
    # it's actually a simple Median-Composite with meta outputs
    logger.info("_mpi_band_basic_comp from vi band: %s, by rule: %s" % (vi, median_composite))
    mpi_band_basic_comp.process_single_band(indir, resolution,
                                            band_name=vi,
                                            composite=median_composite,
                                            outdir=outdir,
                                            nth_of_frequencies=nth_of_frequencies,
                                            batch_size_in_height=batch_size_in_height,
                                            batch_size_in_width=batch_size_in_width,
                                            with_overwrite=with_overwrite,
                                            is_first_band=True,
                                            with_simple_out_band=with_simple_out_band,
                                            with_skip_no_files_comp=with_skip_no_files_comp,
                                            with_individual_meta=False)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("_mpi_band_meta_comp for band: %s, by rule: %s" % (band, median_composite))
        if band == vi:
            logger.warning(f"_mpi_band_meta_comp, band ({band}) is the same as vi ({vi}), "
                           f"it should be processed already, skip.")
            continue
        mpi_band_meta_comp.process_single_band(indir, resolution,
                                               band_name=band,
                                               composite=meta_composite,
                                               outdir=outdir,
                                               nth_of_frequencies=nth_of_frequencies,
                                               batch_size_in_height=batch_size_in_height,
                                               batch_size_in_width=batch_size_in_width,
                                               with_overwrite=with_overwrite,
                                               is_first_band=is_first_band,
                                               with_simple_out_band=with_simple_out_band,
                                               with_skip_no_files_comp=with_skip_no_files_comp)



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
    args_util.add_arg_for_band_prefix_suffix(parser)
    args_util.add_arg_for_simple_out_band(parser)
    args_util.add_arg_for_skip_no_files_comp(parser)
    return parser


def main():
    parser = add_args_parser()
    parser.add_argument('-vi',
                        '--vi_band',
                        help='vi band used for median composite',
                        required=True)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    vi_band = args.vi_band
    nodata_list = args.nodata_list
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    band_prefix = args.band_prefix
    band_suffix = args.band_suffix
    with_simple_out_band = args.with_simple_out_band
    with_skip_no_files_comp = args.with_skip_no_files_comp

    if nth_of_frequencies is not None:
        logger.warning(f"only composite for nth_of_frequencies: {nth_of_frequencies}")

    file_util.mkdir(outdir)

    if nodata_list is None:
        nodata_list = [const.Int16_NoData]
    band_list = args_util.determine_s2_band_list(band_list, with_nbar,
                                                 band_prefix=band_prefix, band_suffix=band_suffix)
    if band_prefix and not vi_band.startswith(band_prefix):
        vi_band = f"{band_prefix}{vi_band}"
    if band_suffix and not vi_band.endswith(band_suffix):
        vi_band = f"{vi_band}{band_suffix}"
    do(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width,
       vi_band, with_overwrite, with_simple_out_band, with_skip_no_files_comp)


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
