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

from awards.common import const
from awards.composite.core.strategy import MetaComposite, NthMaxComposite
from awards.composite.s2 import _median_vi, mpi_band_basic_comp, mpi_band_meta_comp
from awards.util import args_util, comp_util, file_util

# to add py scripts root dir into system path
logger = logging.getLogger(__name__)


def do(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
       batch_size_in_height=None,
       batch_size_in_width=None,
       vi=None, with_overwrite=False, with_simple_out_band=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    max_composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=1)

    # calculate composite meta information output by a sample band
    # for a specific time window, the meta idx/doy should be the same across all bands
    # it's actually a simple Median-Composite with meta outputs
    logger.info("_mpi_band_basic_comp from vi band: %s, by rule: %s" % (vi, max_composite))
    mpi_band_basic_comp.process_single_band(indir, resolution,
                                            band_name=vi,
                                            composite=max_composite,
                                            outdir=outdir,
                                            nth_of_frequencies=nth_of_frequencies,
                                            batch_size_in_height=batch_size_in_height,
                                            batch_size_in_width=batch_size_in_width,
                                            with_overwrite=with_overwrite,
                                            is_first_band=True,
                                            with_simple_out_band=with_simple_out_band,
                                            with_individual_meta=False)

    # retrieve band values according to the meta idx
    composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        if band == vi:
            logger.warning(f"_mpi_band_meta_comp, band ({band}) is the same as vi ({vi}), "
                           f"it should be processed already, skip.")
            continue
        logger.info("_mpi_band_meta_comp for band: %s, by rule: %s" % (band, max_composite))
        mpi_band_meta_comp.process_single_band(indir, resolution,
                                               band_name=band,
                                               composite=composite,
                                               outdir=outdir,
                                               nth_of_frequencies=nth_of_frequencies,
                                               batch_size_in_height=batch_size_in_height,
                                               batch_size_in_width=batch_size_in_width,
                                               with_overwrite=with_overwrite,
                                               is_first_band=is_first_band,
                                               with_simple_out_band=with_simple_out_band)


def main(vi=const.VI_NDVI):
    parser = _median_vi.add_args_parser()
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

    file_util.mkdir(outdir)

    logger.debug("indir: %s, outdir: %s, vi: %s" % (indir, outdir, vi))
    logger.debug("nth_of_frequencies: %s, resolution: %s, band_list: %s, nodata_list: %s, "
                 "batch_size_in_height: %s, batch_size_in_width: %s"
                 % (nth_of_frequencies, resolution, band_list, nodata_list, batch_size_in_height, batch_size_in_width))

    if nodata_list is None:
        nodata_list = [const.Int16_NoData]

    band_list = args_util.determine_s2_band_list(band_list, with_nbar, band_prefix=band_prefix, band_suffix=band_suffix)
    if band_prefix and not vi.startswith(band_prefix):
        vi = f"{band_prefix}{vi}"
    if band_suffix and not vi.endswith(band_suffix):
        vi = f"{vi}{band_suffix}"
    do(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
       batch_size_in_height=batch_size_in_height,
       batch_size_in_width=batch_size_in_width,
       vi=vi,
       with_overwrite=with_overwrite,
       with_simple_out_band=with_simple_out_band)


if __name__ == '__main__':
    """ max VI composite """
    try:
        begin_time = datetime.now()
        logger.info("mpi_max_vi starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_max_vi done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
