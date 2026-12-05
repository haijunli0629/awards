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
from awards.composite.core.strategy import MedianComposite
from awards.composite.s2 import _median_vi, mpi_band_basic_comp
from awards.util import args_util, comp_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = _median_vi.add_args_parser()
    args_util.add_arg_for_delete(parser)
    args = parser.parse_args()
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
    with_delete = args.with_delete
    out_count_of_files = args.out_count_of_files

    file_util.mkdir(outdir)
    if nodata_list is None:
        nodata_list = [0, const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar, band_prefix=band_prefix, band_suffix=band_suffix)

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = MedianComposite(comp_freq, invalid_data=nodata_list)
    logger.debug("composite by rule: %s" % composite)

    files = file_util.list_files(outdir, ".tif", recursive=False)
    if not with_overwrite and out_count_of_files > 0 and out_count_of_files == len(files):
        logger.warning(f"out_count_of_files == {out_count_of_files} in outdir: {outdir}, skip...")
        if with_delete:
            if rank == ROOT:
                logger.info("mpi_band_basic_comp.validate_comp in root rank...")
                mpi_band_basic_comp.validate_comp_then_rm(indir, resolution, band_list, composite, outdir,
                                                          nth_of_frequencies,
                                                          with_simple_out_band, with_individual_meta=True)
        return

    i = 0
    is_first_band = True  # for simple median composite, this is always true to write all empty tif when no source files
    # success = True
    for band in band_list:
        i += 1
        # is_first_band = (i == 1)
        logger.info("_mpi_band_basic_comp from sample band: %s, by rule: %s" % (band, composite))
        try:
            mpi_band_basic_comp.process_single_band(indir, resolution,
                                                    band_name=band,
                                                    composite=composite,
                                                    outdir=outdir,
                                                    nth_of_frequencies=nth_of_frequencies,
                                                    batch_size_in_height=batch_size_in_height,
                                                    batch_size_in_width=batch_size_in_width,
                                                    with_overwrite=with_overwrite,
                                                    is_first_band=is_first_band,
                                                    with_simple_out_band=with_simple_out_band,
                                                    with_individual_meta=True)
        except Exception as e:
            logger.error("error occurred, success as false...")
            logger.exception(e)
            # success = False
            # success = comm.bcast(success, root=ROOT)  # broadcast exception to all processes

    # delete original jp2 files after composite
    if with_delete:
        if rank == ROOT:
            logger.info("mpi_band_basic_comp.validate_comp in root rank...")
            mpi_band_basic_comp.validate_comp_then_rm(indir, resolution, band_list, composite, outdir, nth_of_frequencies,
                                                      with_simple_out_band, with_individual_meta=True)


if __name__ == '__main__':
    """ median composite """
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
