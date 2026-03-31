#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import logging
import math
import os
import tempfile

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import geo_proj_shp_ext
from awards.common import const
from awards.common.const import Satellite
from awards.common.img import DegTilingImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import Composite, CompositeFrequency, NthMaxComposite
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_vi_impl
from awards.util import comp_util, file_util, mpi_util, rf_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0

"""
degree tiling by composite implementation, for All/Valid observations stats
for example: for overlapping pixels from different UTM tiles in a degree tile, we use the mean value directly as the 
final composite value
1. clip utm tiles by degree shp, for band and doy images both
2. mean composite to retrieve values from utm tiles
3. no meta output
"""


def get_band_files(sat: Satellite, base_indir, base_outdir, deg_tile: str, utm_tiles, band, year, nth,
                   composite: Composite, rule="10d.10m", with_overwrite=False):
    comp_img_util = CompImgUtil(sat)
    # HLS.C30.S23W059.CF_1_Week.2021.16.Nnir.tif
    if sat == Satellite.HLS:
        base_prefix = f"{sat.name}.{const.HLS_C30}"
    else:
        base_prefix = f"{sat.name}"
    comp_rule = composite.rule.name
    outdir = f"{base_outdir}/{deg_tile}/{rule}"

    is_skip = False
    band_files = []

    # ---------- check if out_deg_file all exist
    tile = utm_tiles[0]
    subpath = comp_img_util.build_path(sensor="", year="", tile=tile)
    # s2: /gpfs/glad1/Haijun/data/sentinel-2/chn/2019.med.nir.comp.fill.geo.deg/part-01/N31E104/1m.10m
    # S2: 30NXM.CF_10_Day.10m.2023.01.AllObs.tif
    # HLS: /gpfs/glad1/Haijun/data/HLS.out/C30/2021/22/K/F/V/CF_1_Week/HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
    indir = f"{base_indir}/{subpath}/{rule}"
    # 51TYN.CF_1_Month.10m.2019.04.B02.tif
    if sat == Satellite.HLS:
        base_with_nth = f"{base_prefix}.T{tile}.{comp_rule}.{year}.{nth:02d}"
    else:
        base_with_nth = f"{base_prefix}.{tile}.{comp_rule}.10m.{year}.{nth:02d}"
    band_file = f"{indir}/{base_with_nth}.{band}.tif"

    filename = file_util.get_filename_in_path(band_file)
    suffix, interval_str, meta_suffix = comp_img_util.parse_comp_interval_suffix(filename)
    basename = f"{base_prefix}.{deg_tile}"
    # outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(outdir, basename, suffix)
    outfile, _, _, _ = CompImgUtil._gen_related_filepaths(outdir, basename, suffix)
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"all meta file found, skip this comp_suffix: {meta_suffix}, outfile: {outfile}")
        is_skip = True
        return is_skip, band_files, outfile

    for tile in utm_tiles:
        subpath = comp_img_util.build_path(sensor="", year="", tile=tile)
        # s2: /gpfs/glad1/Haijun/data/sentinel-2/chn/2019.med.nir.comp.fill.geo.deg/part-01/N31E104/1m.10m
        # HLS: /gpfs/glad1/Haijun/data/HLS.out/C30/2021/22/K/F/V/CF_1_Week/HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
        indir = f"{base_indir}/{subpath}/{rule}"
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        # base_with_nth = f"{base_prefix}.T{tile}.{comp_rule}.{year}.{nth:02d}"
        if sat == Satellite.HLS:
            base_with_nth = f"{base_prefix}.T{tile}.{comp_rule}.{year}.{nth:02d}"
        else:
            base_with_nth = f"{base_prefix}.{tile}.{comp_rule}.10m.{year}.{nth:02d}"
        band_file = f"{indir}/{base_with_nth}.{band}.tif"
        band_files.append(band_file)  # current band
    return is_skip, band_files, outfile


def do(sat: Satellite, base_indir, base_outdir, deg_tile: str, deg_tile_shp, utm_tiles, band_list, year,
       composite: Composite, rule, resolution, with_overwrite=False, batch_size_in_height=None, batch_size_in_width=None,
       nth_of_frequencies=None):
    comp_cnt = composite.rule.cnt
    comp_range = range(1, comp_cnt + 1)
    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num > comp_cnt:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "and greater than 0 when using composite rule [%s]" %
                                 (num, nth_of_frequencies, comp_cnt, composite.rule))
        comp_range = nth_of_frequencies
        logger.debug("only composite for nth_of_frequencies: %s" % nth_of_frequencies)

    deg_tile = deg_tile.upper()
    comp_cnt = len(comp_range)
    counter = 0
    for i in comp_range:
        counter += 1
        # -----------------------------------find all candidate for all bands
        for band in band_list:
            logger.info(f"deg tiling for composite interval {counter}/{comp_cnt}, nth: {i}, band: {band}")
            is_skip = None
            band_files = None
            outfile = None
            if rank == ROOT:
                is_skip, band_files, outfile = get_band_files(sat, base_indir, base_outdir, deg_tile, utm_tiles,
                                                              band, year, i, composite, rule, with_overwrite)
            is_skip = comm.bcast(is_skip, root=ROOT)
            band_files = comm.bcast(band_files, root=ROOT)
            outfile = comm.bcast(outfile, root=ROOT)

            if is_skip:
                continue
            try:
                _do_tiling(sat, band, band_files, deg_tile_shp, outfile, composite, resolution,
                           batch_size_in_height, batch_size_in_width, with_overwrite)
            except Exception as e:
                logger.error(f"deg tiling for composite interval {counter}/{comp_cnt}, nth: {i}, band: {band}")
                logger.exception(e)  # continue


def _do_tiling(sat: Satellite, band, band_files, tile_shp, outfile, composite: Composite, resolution,
               batch_size_in_height=None, batch_size_in_width=None, with_overwrite=False):
    file_util.mkdir_for_file(outfile)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        # additional tag values used to determine different messages in the same rank
        add_tag = mpi_util.gen_int_from_text(f"obs_img_space.{band}")
        if rank == ROOT:
            tmp_deg_bands = []
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
            exp = False
            exp_msg = None
            try:
                for infile in band_files:
                    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % infile)
                    tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
                    geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
                    tmp_deg_bands.append(tmp_deg_outfile)
                logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
                deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)
            except Exception as e:
                logger.error("broadcast exception to all processes...")
                logger.exception(e)
                exp = True
                exp_msg = e
        else:
            exp = None
            exp_msg = None
        exp = comm.bcast(exp, root=ROOT)  # broadcast exception to all processes
        exp_msg = comm.bcast(exp_msg, root=ROOT)  # broadcast exception to all processes

        if exp:
            raise exp_msg

        if rank == ROOT:
            # tmp_deg_bands = []
            # logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
            # for infile in band_files:
            #     logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % infile)
            #     tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            #     geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
            #     tmp_deg_bands.append(tmp_deg_outfile)
            # logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
            # deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

            # send to other processes
            for i_rank in range(1, rank_size):
                logger.debug(f"rank {rank}/{rank_size}, clip finished, send img_space to rank {i_rank}")
                # COMM.send(df_dict, dest=i)
                req = comm.isend(deg_img_space, dest=i_rank,
                                 tag=i_rank + add_tag)  # nonblocking send, with a specific tag
                req.wait()
        else:
            logger.debug(f"rank {rank}/{rank_size}, recv waiting for img_space...")
            deg_img_space = comm.recv(source=ROOT, tag=rank + add_tag)  # blocking recv

        _core(band, deg_img_space, outfile, batch_size_in_height, batch_size_in_width, composite, with_overwrite)


def _core(band, deg_img_space: DegTilingImgSpace, outfile, batch_size_in_height=None, batch_size_in_width=None,
          composite=None, with_overwrite=False):
    # ==================== read basic info, prepare for mpi running
    info = deg_img_space.info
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
    val_tup_list, _ = _comp_batch(band, deg_img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                  n_batch, n_batch_height, n_batch_width, rank_size, composite)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"comp_out_tif exits and skip: {outfile}")
    else:
        send_obj = (rank, val_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, outfile, height=info.height, width=info.width, geos=info.geos,
                                  proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _comp_batch(band, img_space: DegTilingImgSpace,
                batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                n_batch, n_batch_height, n_batch_width, rank_cnt,
                composite):
    info = img_space.info
    width = info.width
    height = info.height
    logger.debug("_comp_batch, send_recv_img_space_x_arr for band imgs")
    input_df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                       batch_size_in_height, batch_size_in_width,
                                                       n_batch, n_batch_height, n_batch_width, rank_cnt,
                                                       check_dtype=False,
                                                       tag_str=f"mpi_deg_tiling_comp.{band}")  # temporal setting, no check dtype for degre tiling

    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"_comp_batch, rank {rank}/{rank_size}, {batch_idx_in_rank}")
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("_comp_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        df_input = input_df_dict[idx.idx]  # get the df for current batch idx
        # logger.debug("_composite_in_batch, reading input...")
        # df_input = deg_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ini_rows = len(df_input)

        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # initial index

        logger.debug("_comp_batch, do composite...")
        # cal median vi and corresponding idx of safes list @see CompositeMetaSafe
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                 nodata=info.nodata, dtype=info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

        # restore idx
        restored_comp_idx = rf_util.restore_pred(ini_rows, tmp_comp_idx, arr_input_idx,
                                                 nodata=const.Int16_NoData, dtype=np.int16)
        tmp_comp_idx_2d = np.reshape(restored_comp_idx, (ysize, xsize))
        res_comp_idx_tup_list.append((idx.idx, xoff, yoff, tmp_comp_idx_2d))
    return res_comp_val_tup_list, res_comp_idx_tup_list


def do_parallel(sat, year, csv_file, base_indir, base_outdir, comp_rule, deg_tile, band_list, indir_shps, resolution,
                nodata=None, nth_of_frequencies=None, with_overwrite=False,
                batch_size_in_height=None, batch_size_in_width=None):
    tile_dict = None
    if rank == ROOT:
        tile_dict = _mpi_a_deg_tiling_comp_vi_impl.gen_tile_dict(csv_file)
    tile_dict = comm.bcast(tile_dict, root=ROOT)

    deg_tile = deg_tile.upper()
    utm_tiles = tile_dict[deg_tile]

    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    if sat == Satellite.S2:
        comp_freq = comp_util.get_composite_frequency_by_str(comp_rule.split('.')[0])  # 1m.10m
    elif sat == Satellite.HLS or sat == Satellite.L8:
        comp_freq = CompositeFrequency(comp_rule)  # CF_1_Week
    else:
        raise ValueError(f"unknown sat: {sat}")

    file_util.mkdir(base_outdir)
    
    composite = NthMaxComposite(comp_freq, invalid_data=nodata, nth=1)  # use max value for all/valid observations count
    do(sat, base_indir, base_outdir, deg_tile, deg_tile_shp, utm_tiles, band_list, year,
       composite, comp_rule, resolution, with_overwrite, batch_size_in_height, batch_size_in_width, nth_of_frequencies)
