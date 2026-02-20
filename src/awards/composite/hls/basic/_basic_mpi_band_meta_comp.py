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
from awards.common.const import Satellite
from awards.composite.core.mpi import _mpi_band_meta_comp
from awards.composite.core.strategy import MetaComposite
from awards.composite.hls.basic import _basic_mpi_band_basic_comp
from awards.util.rs_file_util import HlsDirUtil, HlsImgUtil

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


def process_single_band(base_indir, base_outdir, year, tile, band_str,
                        composite: MetaComposite,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        is_first_band=False,
                        with_invalid=False,
                        with_skip_no_files_comp=False):
    empty, granule_dirs, infiles, = _basic_mpi_band_basic_comp\
        .get_granules_files(base_indir, year, tile, band_str, composite)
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

    _mpi_band_meta_comp.process_single_band(sat=Satellite.HLS,
                                            granule_dirs=granule_dirs,
                                            year=year,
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
                                            with_invalid=with_invalid)
