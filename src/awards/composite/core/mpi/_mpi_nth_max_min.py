#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging

from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_basic_comp
from awards.composite.core.strategy import NthMaxComposite, NthMinComposite
from awards.util import comp_util

logger = logging.getLogger(__name__)


def do_nth_max(sat: Satellite, year, granule_dirs,
               infiles, in_suffix,
               outdir, out_prefix, out_bandname,
               band_list, nodata_list, frequency, nth_of_frequencies,
               batch_size_in_height, batch_size_in_width, with_overwrite=False,
               nth=1, with_skip_no_files_comp=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=nth)
    logger.debug("composite by rule: %s" % composite)

    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("do_nth_max for band: %s, by rule: %s" % (band, composite))
        _mpi_band_basic_comp.process_single_band(sat=sat,
                                                 year=year,
                                                 granule_dirs=granule_dirs,
                                                 infiles=infiles,
                                                 in_suffix=in_suffix,
                                                 outdir=outdir,
                                                 out_prefix=out_prefix,
                                                 out_bandname=out_bandname,
                                                 composite=composite,
                                                 nth_of_frequencies=nth_of_frequencies,
                                                 batch_size_in_height=batch_size_in_height,
                                                 batch_size_in_width=batch_size_in_width,
                                                 with_overwrite=with_overwrite,
                                                 is_first_band=is_first_band,
                                                 with_skip_no_files_comp=with_skip_no_files_comp)


def do_nth_min(sat: Satellite, year, granule_dirs,
               infiles, in_suffix,
               outdir, out_prefix, out_bandname,
               band_list, nodata_list, frequency, nth_of_frequencies,
               batch_size_in_height, batch_size_in_width, with_overwrite=False,
               nth=1, with_skip_no_files_comp=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = NthMinComposite(comp_freq, invalid_data=nodata_list, nth=nth)

    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("do_nth_min for band: %s, by rule: %s" % (band, composite))
        _mpi_band_basic_comp.process_single_band(sat=sat,
                                                 year=year,
                                                 granule_dirs=granule_dirs,
                                                 infiles=infiles,
                                                 in_suffix=in_suffix,
                                                 outdir=outdir,
                                                 out_prefix=out_prefix,
                                                 out_bandname=out_bandname,
                                                 composite=composite,
                                                 nth_of_frequencies=nth_of_frequencies,
                                                 batch_size_in_height=batch_size_in_height,
                                                 batch_size_in_width=batch_size_in_width,
                                                 with_overwrite=with_overwrite,
                                                 is_first_band=is_first_band,
                                                 with_skip_no_files_comp=with_skip_no_files_comp)
