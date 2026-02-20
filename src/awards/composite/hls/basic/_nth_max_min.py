#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/09/28 15:31
#
#

import logging
import sys

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import Satellite
from awards.composite.core.serial import _band_basic_comp_without_qa
from awards.composite.core.strategy import NthMaxComposite, NthMinComposite
from awards.composite.hls.basic import _basic_mpi_band_basic_comp, _basic_mpi_median_vi
from awards.util import comp_util, file_util
from awards.util.rs_file_util import HlsDirUtil, HlsImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0
pname = MPI.Get_processor_name()


def nth_max(nth):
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
    composite = NthMaxComposite(comp_freq, invalid_data=nodata_list, nth=nth)
    logger.debug("composite by rule: %s" % composite)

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

    i = 0
    for band in band_str_list:
        logger.info("do_nth_max for band: %s, by rule: %s" % (band, composite))
        i += 1

        empty, granule_dirs, infiles, qa_files = \
            _basic_mpi_band_basic_comp.get_granules_files(base_indir, year, tile, band, composite)

        sample_file = infiles[0]
        tile = HlsImgUtil.parse_tile(sample_file)
        year = HlsImgUtil.parse_year(sample_file)
        comp_name = composite.rule.name
        basename = f"HLS.{const.HLS_C30}.T{tile}.{comp_name}.{year}"

        _band_basic_comp_without_qa.process_single_band(sat=Satellite.HLS,
                                                        year=year,
                                                        granule_dirs=granule_dirs,
                                                        infiles=infiles,
                                                        in_suffix=band,
                                                        outdir=outdir,
                                                        out_prefix=basename,
                                                        out_bandname=band,
                                                        composite=composite,
                                                        nth_of_frequencies=nth_of_frequencies,
                                                        batch_size_in_height=batch_size_in_height,
                                                        batch_size_in_width=batch_size_in_width,
                                                        with_overwrite=with_overwrite,
                                                        is_first_band=True,
                                                        with_individual_meta=True,
                                                        with_skip_no_files_comp=False)


def nth_min(nth):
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
    composite = NthMinComposite(comp_freq, invalid_data=nodata_list, nth=nth)
    logger.debug("composite by rule: %s" % composite)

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

    i = 0
    for band in band_str_list:
        logger.info("do_nth_min for band: %s, by rule: %s" % (band, composite))
        i += 1

        empty, granule_dirs, infiles, qa_files = \
            _basic_mpi_band_basic_comp.get_granules_files(base_indir, year, tile, band, composite)

        sample_file = infiles[0]
        tile = HlsImgUtil.parse_tile(sample_file)
        year = HlsImgUtil.parse_year(sample_file)
        comp_name = composite.rule.name
        basename = f"HLS.{const.HLS_C30}.T{tile}.{comp_name}.{year}"

        _band_basic_comp_without_qa.process_single_band(sat=Satellite.HLS,
                                                        year=year,
                                                        granule_dirs=granule_dirs,
                                                        infiles=infiles,
                                                        in_suffix=band,
                                                        outdir=outdir,
                                                        out_prefix=basename,
                                                        out_bandname=band,
                                                        composite=composite,
                                                        nth_of_frequencies=nth_of_frequencies,
                                                        batch_size_in_height=batch_size_in_height,
                                                        batch_size_in_width=batch_size_in_width,
                                                        with_overwrite=with_overwrite,
                                                        is_first_band=True,
                                                        with_individual_meta=True,
                                                        with_skip_no_files_comp=False)
