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

from awards.basic_process import validate_tiff
from awards.common import const
from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_basic_comp
from awards.composite.core.strategy import Composite
from awards.util import comp_util, file_util
from awards.util.rs_file_util import DirUtil, S2ImgUtil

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


def process_single_band(indir, resolution, band_name, composite: Composite, outdir, nth_of_frequencies,
                        batch_size_in_height, batch_size_in_width, with_overwrite=False, is_first_band=False,
                        with_simple_out_band=False, with_skip_no_files_comp=False, with_individual_meta=True):
    granule_dirs = None
    if rank == ROOT:
        granule_dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=True)
    granule_dirs = comm.bcast(granule_dirs, root=ROOT)

    if len(granule_dirs) == 0:
        logger.warning("no granule_dirs found in [%s], skip." % indir)
        return

    # T51TYN_20190506T022551_B01_60m.tif
    suffix = "_{0}_{1}.tif".format(band_name, resolution)
    files = None
    if rank == ROOT:
        files = file_util.list_files(indir, suffix, recursive=True)  # list all band file paths
    files = comm.bcast(files, root=ROOT)

    if len(files) == 0:
        logger.warning("no files found in dir [%s] with suffix [%s] by composite [%s], skip." %
                       (indir, suffix, composite))
        return

    out_band_name = band_name
    if with_simple_out_band:
        out_band_name = S2ImgUtil.parse_simple_band_name(band_name)
    sample_file = files[0]
    tile = S2ImgUtil.parse_tile(sample_file)
    year = S2ImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = "%s.%s.%s.%s" % (tile, comp_name, resolution, year)

    _mpi_band_basic_comp.process_single_band(sat=Satellite.S2,
                                             year=year,
                                             infiles=files,
                                             granule_dirs=granule_dirs,
                                             in_suffix=suffix,
                                             outdir=outdir,
                                             out_prefix=basename,
                                             out_bandname=out_band_name,
                                             composite=composite,
                                             nth_of_frequencies=nth_of_frequencies,
                                             batch_size_in_height=batch_size_in_height,
                                             batch_size_in_width=batch_size_in_width,
                                             with_overwrite=with_overwrite,
                                             is_first_band=is_first_band,
                                             with_skip_no_files_comp=with_skip_no_files_comp,
                                             with_individual_meta=with_individual_meta)


def validate_comp_then_rm(indir, resolution, band_list, composite: Composite, outdir, nth_of_frequencies,
                          with_simple_out_band=False, with_individual_meta=True):
    if rank != ROOT:
        return
    granule_dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=True)

    if len(granule_dirs) == 0:
        logger.warning("no granule_dirs found in [%s], skip." % indir)
        return

    # T51TYN_20190506T022551_B01_60m.tif
    suffix = "_{0}_{1}.tif".format(band_list[0], resolution)
    files = file_util.list_files(granule_dirs[0], suffix, recursive=True)  # list all band file paths

    if len(files) == 0:
        logger.warning("no files found in dir [%s] with suffix [%s] by composite [%s], skip." %
                       (indir, suffix, composite))
        return

    sample_file = files[0]
    tile = S2ImgUtil.parse_tile(sample_file)
    year = S2ImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = "%s.%s.%s.%s" % (tile, comp_name, resolution, year)

    sat = Satellite.S2
    year = year
    granule_dirs = granule_dirs
    outdir = outdir
    out_prefix = basename
    composite = composite
    nth_of_frequencies = nth_of_frequencies
    with_individual_meta = with_individual_meta

    dir_util = DirUtil(sat)
    comp_freq = composite.freq
    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)

    for i in comp_range:
        valid = True
        for band in band_list:
            logger.info(f"validate files in outdir: {outdir}, nth: {i}, band: {band}")
            if with_simple_out_band:
                out_bandname = S2ImgUtil.parse_simple_band_name(band)
            else:
                out_bandname = band

            if with_individual_meta:
                # for simple median composite, we need to record the meta list for each band
                meta_idx_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_IDX}-{out_bandname}.tif"
                meta_doy_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_DOY}-{out_bandname}.tif"
                # meta_granule_outfile = f"{outdir}/{out_prefix}.{i:02d}.{const.STR_META_GRANULE_LIST}-{out_bandname}.csv"
            else:
                meta_idx_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_IDX)
                meta_doy_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, const.STR_META_DOY)
                # meta_granule_outfile = "%s/%s.%02d.%s.csv" % (outdir, out_prefix, i, const.STR_META_GRANULE_LIST)
            comp_outfile = "%s/%s.%02d.%s.tif" % (outdir, out_prefix, i, out_bandname)

            if not validate_tiff.do(meta_idx_outfile):
                logger.error(f"invalid file found and removed: {meta_idx_outfile}")
                file_util.rmdir(meta_idx_outfile)
                valid = False

            if not validate_tiff.do(meta_doy_outfile):
                logger.error(f"invalid file found and removed: {meta_doy_outfile}")
                file_util.rmdir(meta_doy_outfile)
                valid = False

            if not validate_tiff.do(comp_outfile):
                logger.error(f"invalid file found and removed: {comp_outfile}")
                file_util.rmdir(comp_outfile)
                valid = False

        if valid:
            from awards.s2.preprocess import mpi_proc_safes_delete
            cur_granules = dir_util.list_by_comp_freq(granule_dirs, comp_freq, year, i)
            logger.info(f"all valid, remove files in safes: {cur_granules}")
            for safe_dir in cur_granules:
                mpi_proc_safes_delete.delete_for_one_safe(safe_dir)
        else:
            logger.error("invalid tiff found, skip mpi_proc_safes_delete...")
