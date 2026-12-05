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

from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_meta_comp
from awards.composite.core.strategy import MetaComposite
from awards.util import file_util
from awards.util.rs_file_util import S2ImgUtil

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
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_simple_out_band=False,
                        with_invalid=False,
                        with_skip_no_files_comp=False):
    # T51TYN_20190506T022551_B01_60m.tif
    granule_dirs = None
    if rank == ROOT:
        granule_dirs = file_util.list_dirs(indir, ".SAFE", recursive=True)  # list all band file paths
    granule_dirs = comm.bcast(granule_dirs, root=ROOT)
    if len(granule_dirs) == 0:
        logger.warning("no granule_dirs found in dir [%s] by composite [%s], skip."
                       % (indir, composite))
        return

    suffix = "_{0}_{1}.tif".format(band_name, resolution)
    files = None
    if rank == ROOT:
        files = file_util.list_files(indir, suffix, recursive=True)  # list all band file paths
    files = comm.bcast(files, root=ROOT)
    if len(files) == 0:
        logger.warning("no files found in dir [%s] with suffix [%s] by composite [%s], skip."
                       % (indir, suffix, composite))
        return

    out_band_name = band_name
    if with_simple_out_band:
        out_band_name = S2ImgUtil.parse_simple_band_name(band_name)
    sample_file = files[0]
    tile = S2ImgUtil.parse_tile(sample_file)
    year = S2ImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = "%s.%s.%s.%s" % (tile, comp_name, resolution, year)

    _mpi_band_meta_comp.process_single_band(sat=Satellite.S2,
                                            year=year,
                                            granule_dirs=granule_dirs,
                                            infiles=files,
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
                                            with_invalid=with_invalid)
