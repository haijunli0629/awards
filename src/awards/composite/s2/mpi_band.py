#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import itertools
import logging

from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const
from awards.common.const import SAFE_SUFFIX, Satellite
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import Composite
from awards.util import file_util
from awards.util.rs_file_util import S2ImgUtil, S2SafeDirUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def process_single_band(indir, resolution, band_name,
                        composite: Composite,
                        outdir,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        out_band_name=None,
                        with_overwrite=False,
                        is_first_band=True,
                        with_meta=True,
                        months=None,
                        out_nodata=const.Zero):
    # T51TYN_20190506T022551_B01_60m.tif
    suffix = "_{0}_{1}.tif".format(band_name, resolution)

    granule_dirs = None
    files = None

    if rank == ROOT:
        logger.debug("root-op, get all files...")
        if months is not None:
            fmt_months = []
            for month in months:
                fmt_months.append("%02d" % month)
            logger.info("only search candidates in target months: %s" % fmt_months)
            # only list candidate files in target months
            subdir_safes = file_util.list_dirs(indir, suffix=SAFE_SUFFIX, recursive=False)

            tmp_files = []
            tmp_granules = []
            for a_safe_dir in subdir_safes:
                safe_name = file_util.get_filename_in_path(a_safe_dir)
                cur_month = S2SafeDirUtil.parse_month(safe_name)
                if cur_month not in fmt_months:
                    logger.warning("safe: %s, cur_month (%s) not in months: %s, skip." %
                                   (safe_name, cur_month, fmt_months))
                    continue
                a_list_files = file_util.list_files(a_safe_dir, suffix, recursive=True)
                if len(a_list_files) == 0:
                    logger.warning("no files found in safe dir [%s] with suffix [%s] by composite [%s], skip."
                                   % (a_safe_dir, suffix, composite))
                    continue
                tmp_files.append(a_list_files)
                tmp_granules.append([a_safe_dir])
            files = list(itertools.chain.from_iterable(tmp_files))
            granule_dirs = list(itertools.chain.from_iterable(tmp_granules))
        else:
            logger.info("no target months provided, search candidates in indir recursively: %s" % indir)
            files = file_util.list_files(indir, suffix, recursive=True)  # list all band file paths
            granule_dirs = file_util.list_dirs(indir, SAFE_SUFFIX, recursive=False)  # list all band file paths

    granule_dirs = comm.bcast(granule_dirs, root=ROOT)
    files = comm.bcast(files, root=ROOT)

    if len(granule_dirs) == 0:
        logger.warning("no granule_dirs found in dir [%s] with suffix [%s] by composite [%s] recursively, skip."
                       % (indir, suffix, composite))
        return

    if len(files) == 0:
        logger.warning("no files found in dir [%s] with suffix [%s] by composite [%s] recursively, skip."
                       % (indir, suffix, composite))
        return

    sample_file = files[0]
    tile = S2ImgUtil.parse_tile(sample_file)
    year = S2ImgUtil.parse_year(sample_file)
    comp_name = composite.rule.name
    basename = f"S2.{tile}.{comp_name}.{resolution}.{year}"

    if out_band_name is None:
        out_band_name = band_name

    _mpi_band.process_single_band(sat=Satellite.S2,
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
                                  with_meta=with_meta,
                                  out_nodata=out_nodata)
