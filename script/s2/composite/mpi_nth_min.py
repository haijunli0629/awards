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
from awards.composite.s2 import _median_vi, _nth_max_min
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main(nth_min=None):
    parser = _median_vi.add_args_parser()
    parser.add_argument('--nth',
                        type=int,
                        default=1,
                        required=False,
                        help='nth minimum value to select (1-based, default: 1)')
    args = parser.parse_args()
    if nth_min is None:
        nth_min = args.nth
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    nodata_list = args.nodata_list
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_simple_out_band = args.with_simple_out_band
    with_nbar = args.with_nbar
    band_prefix = args.band_prefix
    band_suffix = args.band_suffix

    file_util.mkdir(outdir)

    logger.debug("indir: %s, outdir: %s" % (indir, outdir))
    logger.debug("nth_of_frequencies: %s, resolution: %s, band_list: %s, nodata_list: %s, "
                 "batch_size_in_height: %s, batch_size_in_width: %s"
                 % (nth_of_frequencies, resolution, band_list, nodata_list, batch_size_in_height, batch_size_in_width))

    if nodata_list is None:
        nodata_list = [0, const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar, band_prefix=band_prefix, band_suffix=band_suffix)

    _nth_max_min.do_nth_min(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
                            batch_size_in_height, batch_size_in_width,
                            with_overwrite, nth=nth_min, with_simple_out_band=with_simple_out_band)
    
    
if __name__ == '__main__':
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