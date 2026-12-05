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
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band_basic_comp
from awards.composite.core.strategy import Composite
from awards.util import file_util, mpi_util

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


def _core_do(img_space: ImgSpace,
             meta_idx_out_tif=None,
             comp_out_tif=None,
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

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(info.height / batch_size_in_height)
    n_batch_width = math.ceil(info.width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    comp_val_tup_list, comp_idx_tup_list, _ = _mpi_band_basic_comp.composite_in_batch(img_space, batch_idx_in_rank,
                                                                                      batch_size_in_height,
                                                                                      batch_size_in_width,
                                                                                      n_batch, n_batch_height,
                                                                                      n_batch_width, rank_size,
                                                                                      composite,
                                                                                      with_invalid=with_invalid)

    send_obj = (rank, comp_idx_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, meta_idx_out_tif, height=info.height,
                              width=info.width,
                              geos=info.geos, proj=info.proj,
                              gdal_dtype=gdal.GDT_Int16,
                              nodata=const.Int16_NoData)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, comp_val_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, comp_out_tif,
                              height=info.height, width=info.width,
                              geos=info.geos, proj=info.proj,
                              gdal_dtype=info.gdal_dtype,
                              nodata=info.nodata)


def process_single_band(sat, granule_dirs, infiles,
                        out_prefix, out_bandname,
                        composite: Composite,
                        outdir,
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

    # N19E109.CF_1_Month.10m.2019.10.B08.tif
    meta_idx_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, const.STR_META_IDX)
    comp_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, out_bandname)
    meta_files_csv = "%s/%s.%s.csv" % (outdir, out_prefix, const.STR_META_FILES)
    if not with_overwrite \
            and file_util.exists(comp_outfile) \
            and file_util.exists(meta_idx_outfile) \
            and file_util.exists(meta_files_csv):
        logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
        return

    img_space = ImgSpace(sat, infiles)

    if rank == ROOT:
        logger.info("write meta to file: %s" % meta_files_csv)
        file_util.mkdir_for_file(meta_files_csv)
        with open(meta_files_csv, 'w') as file:
            file.write("idx,file")
            file.write('\n')
            i = 0
            for file_path in img_space.file_paths:
                file.write(f"{i}, {file_path}")
                file.write('\n')
                i += 1

    _core_do(img_space, meta_idx_outfile, comp_outfile,
             batch_size_in_height, batch_size_in_width, composite, with_invalid)

    logger.info("all tasks done for band (%s)..." % out_bandname)


def process_single_band_deg(sat, infiles,
                            out_prefix, out_bandname,
                            composite: Composite,
                            outdir,
                            batch_size_in_height,
                            batch_size_in_width,
                            with_overwrite=False,
                            with_invalid=False):
    n_files = len(infiles)

    if n_files == 0:
        logger.error(f"no input files, infiles: {infiles}")
        return

    # N19E109.CF_1_Month.10m.2019.10.B08.tif
    meta_idx_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, const.STR_META_IDX)
    comp_outfile = "%s/%s.%s.tif" % (outdir, out_prefix, out_bandname)
    meta_files_csv = "%s/%s.%s.csv" % (outdir, out_prefix, const.STR_META_FILES)
    if not with_overwrite \
            and file_util.exists(comp_outfile) \
            and file_util.exists(meta_idx_outfile) \
            and file_util.exists(meta_files_csv):
        logger.warning(f"already processed, comp_outfile: {comp_outfile}, skip.")
        return

    img_space = ImgSpace(sat, infiles)

    if rank == ROOT:
        logger.info("write meta to file: %s" % meta_files_csv)
        file_util.mkdir_for_file(meta_files_csv)
        with open(meta_files_csv, 'w') as file:
            file.write("idx,file")
            file.write('\n')
            i = 0
            for file_path in img_space.file_paths:
                file.write(f"{i}, {file_path}")
                file.write('\n')
                i += 1

    _core_do(img_space, meta_idx_outfile, comp_outfile,
             batch_size_in_height, batch_size_in_width, composite, with_invalid)

    logger.info("all tasks done for band (%s)..." % out_bandname)
