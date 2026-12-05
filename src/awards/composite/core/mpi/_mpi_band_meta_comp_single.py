#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging
import math

from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band_meta_comp
from awards.composite.core.strategy import MetaComposite
from awards.util import file_util, mpi_util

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


def process_single_band(sat: Satellite, granule_dirs, infiles,
                        in_suffix,
                        outdir, out_prefix, out_bandname,
                        composite: MetaComposite,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        with_invalid=False):
    n_granules = len(granule_dirs)
    n_files = len(infiles)
    if n_granules != n_files:
        logger.error(f"n_granules ({n_granules}) != n_files ({n_files}), out_bandname: {out_bandname}, "
                     f"granules: {granule_dirs}, some band files might be missing! ")
        return

    if n_files == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return

    # N18E108.CF_1_Month.10m.2019.10.B02.tif
    meta_idx_file = "%s/%s.%s.tif" % (outdir, out_prefix, const.STR_META_IDX)
    comp_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, out_bandname)
    if not with_overwrite and file_util.exists(comp_outfile):
        logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
        return

    img_space = ImgSpace(sat, infiles)
    _core_do(img_space, comp_outfile, meta_idx_file, batch_size_in_height, batch_size_in_width,
             composite, with_invalid)

    logger.info(f"rank: {rank}/{rank_size}, suffix: {in_suffix}, all tasks done for band ({out_bandname})...")


def process_single_band_deg(sat: Satellite, infiles,
                            in_suffix,
                            outdir, out_prefix, out_bandname,
                            composite: MetaComposite,
                            batch_size_in_height,
                            batch_size_in_width,
                            with_overwrite=False,
                            with_invalid=False):
    if len(infiles) == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return
    meta_idx_file = "%s/%s.%s.tif" % (outdir, out_prefix, const.STR_META_IDX)
    comp_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, out_bandname)
    if not with_overwrite and file_util.exists(comp_outfile):
        logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
        return

    img_space = ImgSpace(sat, infiles)
    _core_do(img_space, comp_outfile, meta_idx_file, batch_size_in_height, batch_size_in_width,
             composite, with_invalid)
    logger.info(f"rank: {rank}/{rank_size}, suffix: {in_suffix}, all tasks done for deg band ({out_bandname})...")


def _core_do(img_space: ImgSpace,
             out_tif,
             meta_idx_file=None,
             batch_size_in_height=None,
             batch_size_in_width=None,
             composite=None,
             with_invalid=False):
    # ==================== read basic info, prepare for mpi running
    info = img_space.info
    if batch_size_in_height is None:
        batch_size_in_height = info.height
    if batch_size_in_width is None:
        batch_size_in_width = info.width

    nodata = img_space.info.nodata
    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(info.height / batch_size_in_height)
    n_batch_width = math.ceil(info.width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    comp_val_tup_list = _mpi_band_meta_comp._composite_in_batch(img_space, meta_idx_file,
                                                                batch_idx_in_rank,
                                                                batch_size_in_height,
                                                                batch_size_in_width,
                                                                n_batch, n_batch_height, n_batch_width, rank_size,
                                                                composite, with_invalid)

    logger.debug(f"rank: {rank}/{rank_size}, meta comp done, send and write to {out_tif}")
    # gathers data in root rank, send data as a tuple
    send_obj = (rank, comp_val_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, out_tif, height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj,
                              gdal_dtype=info.gdal_dtype, nodata=nodata)
