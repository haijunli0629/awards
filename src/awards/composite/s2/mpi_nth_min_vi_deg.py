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
from awards.composite.s2.basic import _nth_max_min_vi, core
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = core.add_args_parser()
    parser.add_argument('-nth_min',
                        '--nth_min',
                        type=int,
                        help="the nth minimum for composite",
                        required=True)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    vi = args.vi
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
    nth_min = args.nth_min

    file_util.mkdir(outdir)

    logger.info(f"nth: {nth_min}, vi: {vi}, indir: {indir}, outdir: {outdir}")

    if nodata_list is None:
        nodata_list = [0, const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar)

    _nth_max_min_vi.do_nth_min_vi(indir, resolution, band_list, nodata_list, frequency, outdir,
                                  nth_start=nth_of_start,
                                  nth_end=nth_of_end,
                                  batch_size_in_height=batch_size_in_height,
                                  batch_size_in_width=batch_size_in_width,
                                  vi=vi,
                                  with_overwrite=with_overwrite,
                                  nthMin=nth_min,
                                  with_invalid=with_invalid)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_nth_min_vi_deg starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_nth_min_vi_deg done, running_time: %s" % running_time)
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
