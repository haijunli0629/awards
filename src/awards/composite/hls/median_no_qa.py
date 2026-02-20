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
from awards.composite.core.strategy import MedianComposite
from awards.composite.hls.basic import _basic_band_basic_comp_no_qa, _basic_mpi_median_vi
from awards.util import comp_util, file_util
from awards.util.rs_file_util import HlsDirUtil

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
    band_str_list = args.band_str_list
    nodata_list = args.nodata_list
    frequency = args.frequency
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    out_count_of_files = args.out_count_of_files
    with_overwrite = args.with_overwrite

    if nth_of_frequencies is not None:
        logger.warning(f"only composite for nth_of_frequencies: {nth_of_frequencies} for frequency: {frequency}")

    if nodata_list is None:
        nodata_list = [const.HLS_NO_DATA]

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    comp_freq = comp_util.get_composite_frequency_by_str(frequency)

    # median composite of the VI band itself to get meta info
    composite = MedianComposite(comp_freq, invalid_data=nodata_list)

    comp_name = composite.rule.name
    subpath = HlsDirUtil.build_path("", year, tile)
    outdir = f"{base_outdir}/{subpath}/{comp_name}"

    if file_util.exists(outdir):
        files = file_util.list_files(outdir, suffix=".tif", recursive=False)
        total_cnt_out = len(files)  # number of batches
        if not with_overwrite and total_cnt_out == out_count_of_files and out_count_of_files != 0:
            logger.warning(f"not overwrite and total_cnt_out == out_cnt_files ({total_cnt_out}), "
                           f"all should have done, exit.")
            return

    is_first_band = True  # for simple median composite, is always true
    for band in band_str_list:
        # calculate composite meta information output by a sample band
        # for a specific time window, the meta idx/doy should be the same across all bands
        # it's actually a simple Median-Composite with meta outputs
        logger.info("median for band: %s, by rule: %s" % (band, composite))
        _basic_band_basic_comp_no_qa.process_single_band(base_indir=base_indir,
                                                         base_outdir=base_outdir,
                                                         year=year,
                                                         tile=tile,
                                                         band_str=band,
                                                         composite=composite,
                                                         nth_of_frequencies=nth_of_frequencies,
                                                         batch_size_in_height=batch_size_in_height,
                                                         batch_size_in_width=batch_size_in_width,
                                                         with_overwrite=with_overwrite,
                                                         is_first_band=is_first_band)


if __name__ == '__main__':
    """ median composite """
    try:
        begin_time = datetime.now()
        logger.info("median starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("median done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
