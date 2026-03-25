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

from awards.common import const, yml_logging
from awards.composite.core.strategy import CntComposite
from awards.composite.s2 import mpi_all_obs, mpi_band
from awards.util import comp_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = mpi_all_obs.add_args_parser()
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
        nodata_list = [1, const.UInt8_NoData]

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = CntComposite(comp_freq, invalid_data=nodata_list)
    mpi_band.process_single_band(indir, resolution,
                                 band_name=const.STR_CLD,
                                 out_band_name="ValidObs",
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
    """ count valid observations including cloudy pixel by using CLOUD MASK file"""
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
        sys.exit(-1)
