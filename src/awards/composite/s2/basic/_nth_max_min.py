#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/09/28 14:33
#
#


import logging

from awards.composite.core.strategy import NthMaxComposite, NthMinComposite
from awards.composite.s2.basic import mpi_band_basic_comp
from awards.util import comp_util

logger = logging.getLogger(__name__)


def do_nth_max(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
               batch_size_in_height, batch_size_in_width, with_overwrite=False,
               nth=1, with_simple_out_band=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=nth)
    logger.debug("composite by rule: %s" % composite)

    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("_nth_max_min.do_nth_max for band: %s, by rule: %s" % (band, composite))
        mpi_band_basic_comp.process_single_band(indir=indir,
                                                resolution=resolution,
                                                band_name=band,
                                                composite=composite,
                                                outdir=outdir,
                                                nth_of_frequencies=nth_of_frequencies,
                                                batch_size_in_height=batch_size_in_height,
                                                batch_size_in_width=batch_size_in_width,
                                                with_overwrite=with_overwrite,
                                                is_first_band=is_first_band,
                                                with_simple_out_band=with_simple_out_band,
                                                with_individual_meta=False)


def do_nth_min(indir, resolution, band_list, nodata_list, frequency, outdir, nth_of_frequencies,
               batch_size_in_height, batch_size_in_width, with_overwrite=False,
               nth=1, with_simple_out_band=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = NthMinComposite(comp_freq, invalid_data=nodata_list, nth=nth)

    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("_nth_max_min.do_nth_min for band: %s, by rule: %s" % (band, composite))
        mpi_band_basic_comp.process_single_band(indir=indir,
                                                resolution=resolution,
                                                band_name=band,
                                                composite=composite,
                                                outdir=outdir,
                                                nth_of_frequencies=nth_of_frequencies,
                                                batch_size_in_height=batch_size_in_height,
                                                batch_size_in_width=batch_size_in_width,
                                                with_overwrite=with_overwrite,
                                                is_first_band=is_first_band,
                                                with_simple_out_band=with_simple_out_band,
                                                with_individual_meta=False)
