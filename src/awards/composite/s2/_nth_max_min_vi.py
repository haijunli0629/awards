#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging

from awards.composite.core.strategy import MetaComposite, NthMaxComposite, NthMinComposite
from awards.composite.s2 import mpi_band_basic_comp_single, mpi_band_meta_comp_single
from awards.util import comp_util

logger = logging.getLogger(__name__)


def do_nth_max_vi(indir, resolution, band_list, nodata_list, frequency, outdir,
                  nth_start, nth_end,
                  batch_size_in_height=None, batch_size_in_width=None,
                  vi=None, with_overwrite=False, with_invalid=False,
                  nthMax=1):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    nth_max_composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=nthMax)
    logger.debug("composite by rule: %s" % nth_max_composite)

    logger.info("do_nth_max_vi for vi: %s, by rule: %s" % (vi, nth_max_composite))
    mpi_band_basic_comp_single.process_single_band_deg(indir=indir, resolution=resolution, band_name=vi,
                                                       composite=nth_max_composite, outdir=outdir, nth_start=nth_start,
                                                       nth_end=nth_end, batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite, with_invalid=with_invalid)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    for band in band_list:
        logger.info("do_nth_max_vi for band: %s, by rule: %s" % (band, meta_composite))
        if band == vi:
            logger.warning(f"band ({band}) equals vi ({vi}), it should be precessed already, skip.")
            continue
        mpi_band_meta_comp_single.process_single_band_deg(indir, resolution,
                                                          band_name=band,
                                                          composite=meta_composite,
                                                          outdir=outdir,
                                                          nth_start=nth_start,
                                                          nth_end=nth_end,
                                                          batch_size_in_height=batch_size_in_height,
                                                          batch_size_in_width=batch_size_in_width,
                                                          with_overwrite=with_overwrite,
                                                          with_invalid=with_invalid)


def do_nth_min_vi(indir, resolution, band_list, nodata_list, frequency, outdir,
                  nth_start, nth_end,
                  batch_size_in_height=None, batch_size_in_width=None,
                  vi=None, with_overwrite=False, with_invalid=False,
                  nthMin=1):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    nth_min_composite = NthMinComposite(comp_freq, invalid_data=nodata_list, nth=nthMin)
    logger.debug("composite by rule: %s" % nth_min_composite)

    logger.info("do_nth_min_vi for vi: %s, by rule: %s" % (vi, nth_min_composite))
    mpi_band_basic_comp_single.process_single_band_deg(indir=indir, resolution=resolution, band_name=vi,
                                                       composite=nth_min_composite, outdir=outdir, nth_start=nth_start,
                                                       nth_end=nth_end, batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite, with_invalid=with_invalid)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    for band in band_list:
        logger.info("do_nth_min_vi for band: %s, by rule: %s" % (band, meta_composite))
        if band == vi:
            logger.warning(f"band ({band}) equals vi ({vi}), it should be precessed already, skip.")
            continue
        mpi_band_meta_comp_single.process_single_band_deg(indir, resolution,
                                                          band_name=band,
                                                          composite=meta_composite,
                                                          outdir=outdir,
                                                          nth_start=nth_start,
                                                          nth_end=nth_end,
                                                          batch_size_in_height=batch_size_in_height,
                                                          batch_size_in_width=batch_size_in_width,
                                                          with_overwrite=with_overwrite,
                                                          with_invalid=with_invalid)
