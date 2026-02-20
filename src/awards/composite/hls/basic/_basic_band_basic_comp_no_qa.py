#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging

from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite
from awards.composite.core.serial import _band_basic_comp_no_qa, _band_basic_comp_without_meta
from awards.composite.core.strategy import Composite
from awards.composite.hls.basic import _basic_mpi_band_basic_comp, _basic_mpi_band_basic_comp_no_qa
from awards.util.rs_file_util import HlsDirUtil, HlsImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

"""
this is the basic composite with meta outputs.
calculate the meta information (idx, doy) for a composite time window
we can pass any basic composite to here. (Median/NthMax/NthMin)
"""


def process_single_band(base_indir, base_outdir, year, tile, band_str,
                        composite: Composite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_skip_no_files_comp=False):
    empty, granule_dirs, infiles = \
        _basic_mpi_band_basic_comp_no_qa.get_granules_files(base_indir, year, tile, band_str, composite)

    if empty:
        logger.warning(f"granule_dirs or infiles are empty, dir: {base_indir}, band_str: {band_str}, "
                       f"composite: {composite}, skip.")
        return

    sample_file = infiles[0]
    tile = HlsImgUtil.parse_tile(sample_file)
    year = HlsImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = f"HLS.{const.HLS_C30}.T{tile}.{comp_name}.{year}"

    subpath = HlsDirUtil.build_path("", year, tile)
    outdir = f"{base_outdir}/{subpath}/{comp_name}"

    _band_basic_comp_no_qa.process_single_band(sat=Satellite.HLS,
                                               year=year,
                                               granule_dirs=granule_dirs,
                                               infiles=infiles,
                                               in_suffix=band_str,
                                               outdir=outdir,
                                               out_prefix=basename,
                                               out_bandname=band_str,
                                               composite=composite,
                                               nth_of_frequencies=nth_of_frequencies,
                                               batch_size_in_height=batch_size_in_height,
                                               batch_size_in_width=batch_size_in_width,
                                               with_overwrite=with_overwrite,
                                               is_first_band=is_first_band,
                                               with_skip_no_files_comp=with_skip_no_files_comp)


def process_single_band_without_meta(base_indir, base_outdir, year, tile, band_str,
                                     composite: Composite,
                                     nth_of_frequencies,
                                     batch_size_in_height,
                                     batch_size_in_width,
                                     with_overwrite=False,
                                     is_first_band=False,
                                     with_skip_no_files_comp=False,
                                     out_bandname=None,
                                     replace_nodata_with_zero=False):
    empty, granule_dirs, infiles, = _basic_mpi_band_basic_comp \
        .get_granules_files_by_common_band_str(base_indir, year, tile, band_str, composite)

    if empty:
        logger.warning(f"granule_dirs or infiles are empty, dir: {base_indir}, band_str: {band_str}, "
                       f"composite: {composite}, skip.")
        return

    sample_file = infiles[0]
    tile = HlsImgUtil.parse_tile(sample_file)
    year = HlsImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = f"HLS.{const.HLS_C30}.T{tile}.{comp_name}.{year}"

    subpath = HlsDirUtil.build_path("", year, tile)
    outdir = f"{base_outdir}/{subpath}/{comp_name}"

    if out_bandname is None:
        out_bandname = band_str
    _band_basic_comp_without_meta.process_single_band(sat=Satellite.HLS,
                                                      year=year,
                                                      granule_dirs=granule_dirs,
                                                      infiles=infiles,
                                                      in_suffix=band_str,
                                                      outdir=outdir,
                                                      out_prefix=basename,
                                                      out_bandname=out_bandname,
                                                      composite=composite,
                                                      nth_of_frequencies=nth_of_frequencies,
                                                      batch_size_in_height=batch_size_in_height,
                                                      batch_size_in_width=batch_size_in_width,
                                                      with_overwrite=with_overwrite,
                                                      is_first_band=is_first_band,
                                                      with_skip_no_files_comp=with_skip_no_files_comp,
                                                      replace_nodata_with_zero=replace_nodata_with_zero)
