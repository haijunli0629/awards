#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#




import logging

from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_basic_comp, _mpi_band_meta_comp
from awards.composite.core.strategy import MedianComposite, MetaComposite
from awards.util import comp_util

logger = logging.getLogger(__name__)


def do(sat: Satellite, year, granule_dirs, infiles, in_suffix,
       outdir, out_prefix,
       band_list, nodata_list, frequency,
       nth_of_frequencies,
       batch_size_in_height=None, batch_size_in_width=None,
       vi=None, with_overwrite=False, with_skip_no_files_comp=False):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    median_composite = MedianComposite(comp_freq, invalid_data=nodata_list)

    # calculate composite meta information output by a sample band
    # for a specific time window, the meta idx/doy should be the same across all bands
    # it's actually a simple Median-Composite with meta outputs
    logger.info("core_mpi_band_basic_comp from vi band: %s, by rule: %s" % (vi, median_composite))
    _mpi_band_basic_comp.process_single_band(sat=sat,
                                             year=year,
                                             granule_dirs=granule_dirs,
                                             infiles=infiles,
                                             in_suffix=in_suffix,
                                             outdir=outdir,
                                             out_prefix=out_prefix,
                                             out_bandname=vi,
                                             composite=median_composite,
                                             nth_of_frequencies=nth_of_frequencies,
                                             batch_size_in_height=batch_size_in_height,
                                             batch_size_in_width=batch_size_in_width,
                                             with_overwrite=with_overwrite,
                                             is_first_band=True,
                                             with_skip_no_files_comp=with_skip_no_files_comp,
                                             with_individual_meta=False)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    i = 0
    for band in band_list:
        i += 1
        is_first_band = (i == 1)
        logger.info("core_mpi_band_meta_comp for band: %s, by rule: %s" % (band, median_composite))
        if band == vi:
            logger.warning(f"core_mpi_band_meta_comp, band ({band}) is the same as vi ({vi}), "
                           f"it should be processed already, skip.")
            continue

        _mpi_band_meta_comp.process_single_band(sat=sat,
                                                year=year,
                                                granule_dirs=granule_dirs,
                                                infiles=infiles,
                                                in_suffix=in_suffix,
                                                outdir=outdir,
                                                out_prefix=out_prefix,
                                                out_bandname=band,
                                                composite=meta_composite,
                                                nth_of_frequencies=nth_of_frequencies,
                                                batch_size_in_height=batch_size_in_height,
                                                batch_size_in_width=batch_size_in_width,
                                                with_overwrite=with_overwrite,
                                                is_first_band=is_first_band,
                                                with_skip_no_files_comp=with_skip_no_files_comp)
