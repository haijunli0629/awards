#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.composite.core.strategy import MedianComposite
from awards.composite.s2.basic import core, mpi_band_basic_comp_single
from awards.util import args_util, comp_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = core.add_args_parser()
    args_util.add_arg_for_band_prefix_suffix(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    nodata_list = args.nodata_list
    frequency = args.frequency
    outdir = args.outdir
    nth_of_start = args.nth_of_start
    nth_of_end = args.nth_of_end
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_invalid = args.with_invalid
    with_nbar = args.with_nbar
    band_suffix = args.band_suffix

    file_util.mkdir(outdir)
    if nodata_list is None:
        nodata_list = [0, const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar, band_suffix=band_suffix)

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = MedianComposite(comp_freq, invalid_data=nodata_list)
    logger.debug("composite by rule: %s" % composite)

    for band in band_list:
        logger.info("_mpi_band_basic_comp_deg for band: %s, by rule: %s" % (band, composite))
        mpi_band_basic_comp_single.process_single_band_deg(indir=indir, resolution=resolution, band_name=band,
                                                           composite=composite, outdir=outdir, nth_start=nth_of_start,
                                                           nth_end=nth_of_end,
                                                           batch_size_in_height=batch_size_in_height,
                                                           batch_size_in_width=batch_size_in_width,
                                                           with_overwrite=with_overwrite, with_invalid=with_invalid)


def mpiabort_excepthook(type, value, traceback):
    comm.Abort()
    sys.__excepthook__(type, value, traceback)


if __name__ == '__main__':
    """ median composite for deg """
    try:
        begin_time = datetime.now()
        logger.info("mpi_median_deg starting...")

        sys.excepthook = mpiabort_excepthook
        main()
        sys.excepthook = sys.__excepthook__

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_median_deg done, running_time: %s" % running_time)
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        comm.abort()
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
