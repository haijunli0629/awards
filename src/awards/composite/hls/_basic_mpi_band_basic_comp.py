#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#




import logging

from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite, Sensor
from awards.composite.core.mpi import _mpi_band_basic_comp
from awards.composite.core.strategy import Composite
from awards.util import file_util
from awards.util.rs_file_util import HlsDirUtil, HlsImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0

"""
this is the basic composite with meta outputs.
calculate the meta information (idx, doy) for a composite time window
we can pass any basic composite to here. (Median/NthMax/NthMin)
"""


def get_granules_files_by_common_band_str(base_indir, year, tile, band_str, composite: Composite):
    l30_subpath = HlsDirUtil.build_path(Sensor.L30.name, year, tile)
    l30_indir = f"{base_indir}/{l30_subpath}"

    l30_granule_dirs = file_util.list_dirs(l30_indir, suffix="v2.0", recursive=False)
    if len(l30_granule_dirs) == 0:
        logger.warning("no l30_granule_dirs found in l30_indir [%s], skip." % l30_indir)

    l30_files = file_util.list_files(l30_indir, suffix=f"{band_str}.tif", recursive=True)
    if len(l30_files) == 0:
        logger.warning("no l30_files found in dir [%s] with band_str [%s], skip." % (l30_indir, band_str))

    s30_subpath = HlsDirUtil.build_path(Sensor.S30.name, year, tile)
    s30_indir = f"{base_indir}/{s30_subpath}"
    s30_granule_dirs = file_util.list_dirs(s30_indir, suffix="v2.0", recursive=False)
    if len(s30_granule_dirs) == 0:
        logger.warning("no s30_granule_dirs found in s30_indir [%s], skip." % s30_indir)

    s30_files = file_util.list_files(s30_indir, suffix=f"{band_str}.tif", recursive=True)
    if len(s30_files) == 0:
        logger.warning("no s30_files found in dir [%s] with band_str [%s], skip." % (s30_indir, band_str))

    infiles = l30_files + s30_files
    granule_dirs = l30_granule_dirs + s30_granule_dirs
    empty = False
    if len(granule_dirs) == 0:
        logger.warning("no l30/s30 granule_dirs found in dir [%s] , skip." % base_indir)
        empty = True
    if len(infiles) == 0:
        logger.warning("no l30/s30 files found in dir [%s] with band_str [%s] by composite [%s], skip."
                       % (base_indir, band_str, composite))
        empty = True

    return empty, granule_dirs, infiles


def get_granules_files(base_indir, year, tile, band_str, composite: Composite):
    l30_subpath = HlsDirUtil.build_path(Sensor.L30.name, year, tile)
    l30_indir = f"{base_indir}/{l30_subpath}"
    l30_files = []
    l30_qa_files = []
    l30_granule_dirs = []
    in_sensor_dict = (band_str in const.HLS_L30_BAND_DICT) or (band_str in const.HLS_S30_BAND_DICT)
    if band_str in const.HLS_L30_BAND_DICT or not in_sensor_dict:
        l30_granule_dirs = file_util.list_dirs(l30_indir, suffix="v2.0", recursive=False)
        if len(l30_granule_dirs) == 0:
            logger.warning("no l30_granule_dirs found in l30_indir [%s], skip." % l30_indir)

        l30_bandname = const.HLS_L30_BAND_DICT.get(band_str, band_str)
        l30_files = file_util.list_files(l30_indir, suffix=f"{l30_bandname}.tif", recursive=True)
        if len(l30_files) == 0:
            logger.warning("no l30_files found in dir [%s] with band_str [%s], bandname [%s], skip."
                           % (l30_indir, band_str, l30_bandname))
        l30_qa_files = file_util.list_files(l30_indir, suffix=f"{const.STR_QA}.tif", recursive=True)
        if len(l30_qa_files) == 0:
            logger.warning("no l30_qa_files found in dir [%s], bandname [%s], skip." % (l30_indir, l30_bandname))

    s30_subpath = HlsDirUtil.build_path(Sensor.S30.name, year, tile)
    s30_indir = f"{base_indir}/{s30_subpath}"
    s30_files = []
    s30_qa_files = []
    s30_granule_dirs = []
    if band_str in const.HLS_S30_BAND_DICT or not in_sensor_dict:
        s30_granule_dirs = file_util.list_dirs(s30_indir, suffix="v2.0", recursive=False)
        if len(s30_granule_dirs) == 0:
            logger.warning("no s30_granule_dirs found in s30_indir [%s], skip." % s30_indir)

        s30_bandname = const.HLS_S30_BAND_DICT.get(band_str, band_str)
        s30_files = file_util.list_files(s30_indir, suffix=f"{s30_bandname}.tif", recursive=True)
        if len(s30_files) == 0:
            logger.warning("no s30_files found in dir [%s] with band_str [%s], bandname [%s], skip."
                           % (s30_indir, band_str, s30_bandname))
        s30_qa_files = file_util.list_files(s30_indir, suffix=f"{const.STR_QA}.tif", recursive=True)
        if len(s30_qa_files) == 0:
            logger.warning("no s30_qa_files found in dir [%s], bandname [%s], skip." % (s30_indir, s30_bandname))

    infiles = l30_files + s30_files
    qa_files = l30_qa_files + s30_qa_files
    granule_dirs = l30_granule_dirs + s30_granule_dirs
    empty = False
    if len(granule_dirs) == 0:
        logger.warning("no l30/s30 granule_dirs found in dir [%s] , skip." % base_indir)
        empty = True
    if len(infiles) == 0:
        logger.warning("no l30/s30 files found in dir [%s] with band_str [%s] by composite [%s], skip."
                       % (base_indir, band_str, composite))
        empty = True
    if len(qa_files) == 0:
        logger.warning("no l30/s30 qa files found in dir [%s] by composite [%s], skip." % (base_indir, composite))

    return empty, granule_dirs, infiles, qa_files


def process_single_band(base_indir, base_outdir, year, tile, band_str,
                        composite: Composite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_skip_no_files_comp=False,
                        with_individual_meta=True):
    empty, granule_dirs, infiles, qafiles = get_granules_files(base_indir, year, tile, band_str, composite)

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

    _mpi_band_basic_comp.process_single_band(sat=Satellite.HLS,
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
                                             with_skip_no_files_comp=with_skip_no_files_comp,
                                             with_individual_meta=with_individual_meta)
