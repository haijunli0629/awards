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
from awards.composite.core.strategy import CntComposite
from awards.composite.hls.basic import _basic_band_basic_comp, _basic_mpi_median_vi
from awards.util import comp_util

logger = logging.getLogger(__name__)


def main():
    parser = _basic_mpi_median_vi.add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    base_indir = args.base_indir
    base_outdir = args.base_outdir
    year = args.year
    tile = args.tile
    nodata_list = args.nodata_list
    frequency = args.frequency
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    if nth_of_frequencies is not None:
        logger.warning(f"only composite for nth_of_frequencies: {nth_of_frequencies} for frequency: {frequency}")

    if nodata_list is None:
        nodata_list = [1, const.UInt8_NoData]  # exclude NoData (255) and cloudy (1) for valid obs. stats

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = CntComposite(comp_freq, invalid_data=nodata_list)

    band = const.STR_CLD_MSK
    logger.info("CntComposite for band: %s, by rule: %s" % (band, composite))
    _basic_band_basic_comp.process_single_band_without_meta(base_indir=base_indir,
                                                            base_outdir=base_outdir,
                                                            year=year,
                                                            tile=tile,
                                                            band_str=band,
                                                            composite=composite,
                                                            nth_of_frequencies=nth_of_frequencies,
                                                            batch_size_in_height=batch_size_in_height,
                                                            batch_size_in_width=batch_size_in_width,
                                                            with_overwrite=with_overwrite,
                                                            is_first_band=True,
                                                            out_bandname=const.STR_VALID_OBS,
                                                            replace_nodata_with_zero=True)


if __name__ == '__main__':
    """ count composite for valid obs."""
    try:
        begin_time = datetime.now()
        logger.info("valid.obs starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("valid.obs, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
