#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging

from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_basic_comp_single, _mpi_band_meta_comp_single
from awards.composite.core.strategy import MetaComposite, NthMaxComposite, NthMinComposite
from awards.util import comp_util

logger = logging.getLogger(__name__)


def do_nth_max_vi(sat: Satellite,
                  granule_dirs,
                  infiles,
                  outdir, out_prefix,
                  band_list, nodata_list, frequency,
                  batch_size_in_height=None, batch_size_in_width=None,
                  vi=None, with_overwrite=False, with_invalid=False,
                  nthMax=1):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    nth_max_composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=nthMax)
    logger.debug("composite by rule: %s" % nth_max_composite)

    logger.info("core_mpi_band_basic_comp_single for vi: %s, by rule: %s" % (vi, nth_max_composite))
    _mpi_band_basic_comp_single.process_single_band(sat=sat,
                                                    granule_dirs=granule_dirs,
                                                    infiles=infiles,
                                                    out_prefix=out_prefix,
                                                    out_bandname=vi,
                                                    composite=nth_max_composite,
                                                    outdir=outdir,
                                                    batch_size_in_height=batch_size_in_height,
                                                    batch_size_in_width=batch_size_in_width,
                                                    with_overwrite=with_overwrite,
                                                    with_invalid=with_invalid)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    for band in band_list:
        logger.info("core_mpi_band_basic_comp_single for band: %s, by rule: %s" % (band, meta_composite))
        if band == vi:
            logger.warning(f"band ({band}) equals vi ({vi}), it should be precessed already, skip.")
            continue

        _mpi_band_meta_comp_single.process_single_band(sat=sat,
                                                       granule_dirs=granule_dirs,
                                                       infiles=infiles,
                                                       in_suffix=band,
                                                       outdir=outdir,
                                                       out_prefix=out_prefix,
                                                       out_bandname=band,
                                                       composite=meta_composite,
                                                       batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite,
                                                       with_invalid=with_invalid)


def do_nth_min_vi(sat: Satellite, granule_dirs,
                  infiles,
                  outdir, out_prefix,
                  band_list, nodata_list, frequency,
                  batch_size_in_height=None, batch_size_in_width=None,
                  vi=None, with_overwrite=False, with_invalid=False,
                  nthMin=1):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    nth_min_composite = NthMinComposite(comp_freq, invalid_data=nodata_list, nth=nthMin)
    logger.debug("composite by rule: %s" % nth_min_composite)

    logger.info("core_mpi_band_basic_comp_single for vi: %s, by rule: %s" % (vi, nth_min_composite))
    _mpi_band_basic_comp_single.process_single_band(sat=sat,
                                                    granule_dirs=granule_dirs,
                                                    infiles=infiles,
                                                    out_prefix=out_prefix,
                                                    out_bandname=vi,
                                                    composite=nth_min_composite,
                                                    outdir=outdir,
                                                    batch_size_in_height=batch_size_in_height,
                                                    batch_size_in_width=batch_size_in_width,
                                                    with_overwrite=with_overwrite,
                                                    with_invalid=with_invalid)

    # retrieve band values according to the meta idx
    meta_composite = MetaComposite(comp_freq, invalid_data=nodata_list)
    for band in band_list:
        logger.info("core_mpi_band_basic_comp_single for band: %s, by rule: %s" % (band, meta_composite))
        if band == vi:
            logger.warning(f"band ({band}) equals vi ({vi}), it should be precessed already, skip.")
            continue

        _mpi_band_meta_comp_single.process_single_band(sat=sat,
                                                       granule_dirs=granule_dirs,
                                                       infiles=infiles,
                                                       in_suffix=band,
                                                       outdir=outdir,
                                                       out_prefix=out_prefix,
                                                       out_bandname=band,
                                                       composite=meta_composite,
                                                       batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite,
                                                       with_invalid=with_invalid)
