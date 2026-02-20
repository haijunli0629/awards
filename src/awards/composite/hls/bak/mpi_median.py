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
from awards.composite.hls.basic import _basic_mpi_band_basic_comp, _basic_mpi_median_vi
from awards.util import comp_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = _basic_mpi_median_vi.add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    base_indir = args.base_indir
    base_outdir = args.base_outdir
    year = args.year
    tile = args.tile
    band_str_list = args.band_str_list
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

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    median_composite = MedianComposite(comp_freq, invalid_data=nodata_list)

    is_first_band = True  # for simple median composite, is always true
    for band in band_str_list:
        # calculate composite meta information output by a sample band
        # for a specific time window, the meta idx/doy should be the same across all bands
        # it's actually a simple Median-Composite with meta outputs
        logger.info("mpi_median for band: %s, by rule: %s" % (band, median_composite))
        _basic_mpi_band_basic_comp.process_single_band(base_indir=base_indir,
                                                       base_outdir=base_outdir,
                                                       year=year,
                                                       tile=tile,
                                                       band_str=band,
                                                       composite=median_composite,
                                                       nth_of_frequencies=nth_of_frequencies,
                                                       batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite,
                                                       is_first_band=is_first_band)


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
