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

from composite_agg.core.mpi import _mpi_band_basic_comp
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import Satellite
from awards.composite.core.strategy import Composite, MedianComposite
from awards.util import args_util, comp_util, file_util
from awards.util.rs_file_util import S2ImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def add_args_parser():
    parser = argparse.ArgumentParser(description="count observation composite")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="tile, e.g., N40W100")
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="year, e.g., 2022")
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
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)
    args_util.add_arg_for_band_prefix_suffix(parser)
    args_util.add_arg_for_simple_out_band(parser)
    return parser


def process_single_band(year, indir, resolution, tile, band_name,
                        composite: Composite,
                        outdir,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        with_simple_out_band=False):
    files = file_util.list_files(indir, f".{band_name}.tif", recursive=False)  # list all band file paths
    if len(files) == 0:
        logger.warning("no files found in dir [%s] with band name [%s], skip." % (indir, band_name))
        return

    out_band_name = band_name
    if with_simple_out_band:
        out_band_name = S2ImgUtil.parse_simple_band_name(band_name)
    sample_file = files[0]
    # tile = S2ImgUtil.parse_tile(sample_file)
    # year = S2ImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = "S2.%s.%s.%s.%s" % (tile, comp_name, resolution, year)

    comp_outfile = "%s/%s.%s.tif" % (outdir, basename, out_band_name)
    _mpi_band_basic_comp.process_single_band(sat=Satellite.S2,
                                             infiles=sorted(files),
                                             comp_outfile=comp_outfile,
                                             composite=composite,
                                             batch_size_in_height=batch_size_in_height,
                                             batch_size_in_width=batch_size_in_width,
                                             with_overwrite=with_overwrite)


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    year = args.year
    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    nodata_list = args.nodata_list
    frequency = args.frequency
    tile = args.tile
    outdir = args.outdir
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_simple_out_band = args.with_simple_out_band
    with_nbar = args.with_nbar
    band_prefix = args.band_prefix
    band_suffix = args.band_suffix

    file_util.mkdir(outdir)
    if nodata_list is None:
        nodata_list = [0, const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar, band_prefix=band_prefix, band_suffix=band_suffix)

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = MedianComposite(comp_freq, invalid_data=nodata_list)
    logger.debug("composite by rule: %s" % composite)

    for band in band_list:
        logger.info("_mpi_band_basic_comp from sample band: %s, by rule: %s" % (band, composite))
        try:
            process_single_band(year, indir, resolution,
                                tile=tile,
                                band_name=band,
                                composite=composite,
                                outdir=outdir,
                                batch_size_in_height=batch_size_in_height,
                                batch_size_in_width=batch_size_in_width,
                                with_overwrite=with_overwrite,
                                with_simple_out_band=with_simple_out_band)
        except Exception as e:
            logger.exception(e)


if __name__ == '__main__':
    """ median composite """
    try:
        begin_time = datetime.now()
        logger.info("mpi_median starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_median done, running_time: %s" % running_time)
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
