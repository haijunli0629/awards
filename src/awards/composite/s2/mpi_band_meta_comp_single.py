#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_meta_comp_single
from awards.composite.core.strategy import MetaComposite
from awards.util import file_util
from awards.util.rs_file_util import S2DegCompImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0

"""
this is the second composite according to existing meta idx image during a composite time window
we can pass any complex composite (MetaComposite) to here as long as we have the corresponding meta idx. 

    such as MedianVI/MaxVI/NthMaxVI

we could retrieve band values according to the meta idx
"""


def process_single_band(indir, resolution, band_name,
                        composite: MetaComposite,
                        outdir,
                        nth_start,
                        nth_end,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        with_invalid=False):
    # N18E108.CF_1_Month.10m.2019.10.B02.tif
    files = []
    suffix = ""
    granule_dirs = []
    for i in np.arange(nth_start, nth_end + 1):
        suffix = f"{i:02d}.{band_name}.tif"
        tmp_files = file_util.list_files(indir, suffix, recursive=True)  # list all band file paths
        if len(tmp_files) != 1:
            raise ValueError(f"must be only 1 file in dir ({indir} with suffix: {suffix}: files: {tmp_files}")
        files.append(tmp_files[0])

        tmp_granule_dirs = file_util.list_dirs(indir, ".SAFE", recursive=True)  # list all band file paths
        if len(tmp_granule_dirs) != 1:
            raise ValueError(f"must be only 1 granule_dir in dir ({indir} with suffix: {suffix}: "
                             f"granule_dirs: {tmp_granule_dirs}")
        granule_dirs.append(tmp_granule_dirs[0])

    if len(files) == 0:
        logger.warning(f"no files found in dir ({indir}) for range [{nth_start}, {nth_end}], skip.")
        return

    # N19E109.CF_1_Month.10m.2019.10.B08.tif
    sample_file = files[0]
    filename = file_util.get_filename_in_path(sample_file)
    tile = S2DegCompImgUtil.parse_tile(filename)
    year = S2DegCompImgUtil.parse_year(filename)
    comp_name = composite.rule.name
    basename = "%s.%s.%s.%s.%s" % (tile, comp_name, resolution, year, f"{nth_start:02d}_{nth_end:02d}")

    _mpi_band_meta_comp_single.process_single_band(sat=Satellite.S2,
                                                   granule_dirs=granule_dirs,
                                                   infiles=files,
                                                   in_suffix=suffix,
                                                   outdir=outdir,
                                                   out_prefix=basename,
                                                   out_bandname=band_name,
                                                   composite=composite,
                                                   batch_size_in_height=batch_size_in_height,
                                                   batch_size_in_width=batch_size_in_width,
                                                   with_overwrite=with_overwrite,
                                                   with_invalid=with_invalid)


def process_single_band_deg(indir, resolution, band_name,
                            composite: MetaComposite,
                            outdir,
                            nth_start,
                            nth_end,
                            batch_size_in_height,
                            batch_size_in_width,
                            with_overwrite=False,
                            with_invalid=False):
    # N18E108.CF_1_Month.10m.2019.10.B02.tif
    files = []
    suffix = ""
    for i in np.arange(nth_start, nth_end + 1):
        suffix = f"{i:02d}.{band_name}.tif"
        tmp_files = file_util.list_files(indir, suffix, recursive=True)
        if len(tmp_files) != 1:
            raise ValueError(f"must be only 1 file in dir ({indir} with suffix: {suffix}: files: {tmp_files}")
        files.append(tmp_files[0])

    if len(files) == 0:
        logger.warning(f"no files found in dir ({indir}) for range [{nth_start}, {nth_end}], skip.")
        return

    sample_file = files[0]
    filename = file_util.get_filename_in_path(sample_file)
    tile = S2DegCompImgUtil.parse_tile(filename)
    year = S2DegCompImgUtil.parse_year(filename)
    comp_name = composite.rule.name
    basename = "%s.%s.%s.%s.%s" % (tile, comp_name, resolution, year, f"{nth_start:02d}_{nth_end:02d}")

    _mpi_band_meta_comp_single.process_single_band_deg(sat=Satellite.S2,
                                                       infiles=files,
                                                       in_suffix=suffix,
                                                       outdir=outdir,
                                                       out_prefix=basename,
                                                       out_bandname=band_name,
                                                       composite=composite,
                                                       batch_size_in_height=batch_size_in_height,
                                                       batch_size_in_width=batch_size_in_width,
                                                       with_overwrite=with_overwrite,
                                                       with_invalid=with_invalid)
