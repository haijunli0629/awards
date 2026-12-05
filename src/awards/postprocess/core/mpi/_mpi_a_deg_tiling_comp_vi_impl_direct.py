#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import itertools
import logging
import math
import os
import tempfile

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.basic_process import clip_by_shp, geo_proj_shp_ext
from awards.common import const
from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.common.img import DegTilingImgSpace, ImgSpace
from awards.composite.core.mpi import _mpi_band, _mpi_band_meta_comp
from awards.composite.core.strategy import Composite, CompositeFrequency, MedianComposite, MetaComposite
from awards.util import comp_util, file_util, mpi_util, rf_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0

"""
degree tiling by composite implementation
for example: for overlapping pixels from different UTM tiles in a degree tile, we use the median value as the final
composite value, thus the corresponding UTM tile will be the metadata index for the pixel
1. clip utm tiles by degree shp, for band and doy images both
2. median-NIR composite to get meta idx and meta doy
3. meta-composite to retrieve values from utm tiles
"""


def gen_tile_dict(incsv):
    df = pd.read_csv(incsv)
    tile_dict = df.groupby('deg_tile')['utm_tile'].apply(list).to_dict()
    return tile_dict


def get_band_doy_files(sat: Satellite, band_list, utm_tiles, base_indir, comp_rule, deg_tile,
                       with_individual_meta=False):
    all_band_files = []
    all_doy_files = []
    comp_img_util = CompImgUtil(sat)
    # -----------------------------------find all candidate for all bands
    for band in band_list:
        # sr = band.split('_')[1]
        # TMP_CODE
        # if sr in const.S2_SR_LIST_20m:
        #    band = f"{band}.20m"
        band_files_in_tile = []
        for tile in utm_tiles:
            subpath = comp_img_util.build_path(sensor="", year="", tile=tile)
            # indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
            # s2: ~/data/sentinel-2/chn/2019.med.nir.comp.fill.geo.deg/part-01/N31E104/1m.10m
            # HLS: ~/data/HLS.out/C30/2021/22/K/F/V/CF_1_Week/HLS.C30.T22KFV.CF_1_Week.2021.16.Red.tif
            indir = f"{base_indir}/{subpath}/{comp_rule}"
            if not file_util.exists(indir):
                logger.warning(f"indir ({indir}) not exists, the tile ({tile}) might not be downloaded, skip.")
                continue
            # list files by band name, containing time-series images
            # 51TYN.CF_1_Month.10m.2019.04.B02.tif
            band_suffix = ".%s.tif" % band
            band_files = file_util.list_files(indir, band_suffix, recursive=False)
            cnt_band = len(band_files)
            if cnt_band == 0:
                logger.warning("no files found for deg_tile (%s) by band suffix (%s) in dir (%s), skip." %
                               (deg_tile, band_suffix, indir))
                continue
            band_files_in_tile.append(band_files)  # current band
            all_band_files.append(band_files)  # all bands

            # doy files
            meta_suffix = ""
            if with_individual_meta:
                meta_suffix = f"-{band}"
            doy_files = file_util.list_files(indir, f".{const.STR_META_DOY}{meta_suffix}.tif", recursive=False)
            cnt_doy = len(doy_files)
            if cnt_doy != cnt_band:
                band_intvs = set()
                for band_file in band_files:
                    filename = file_util.get_filename_in_path(band_file)
                    intv = filename.split('.')[4]
                    band_intvs.add(intv)
                doy_intvs = set()
                for doy_file in doy_files:
                    filename = file_util.get_filename_in_path(doy_file)
                    intv = filename.split('.')[4]
                    doy_intvs.add(intv)
                s1 = band_intvs.difference(doy_intvs)
                s2 = doy_intvs.difference(band_intvs)
                dif_intvs = s1.union(s2)
                logger.error(f"doy_intvs and band_intvs are different, deg: {tile}, dif_intvs: {dif_intvs}")
                raise ValueError(f"cnt_doy ({cnt_doy}) != cnt_band ({cnt_band}) for tile ({tile}) "
                                 f"by meta_suffix ({meta_suffix}), band suffix ({band_suffix}) in dir ({indir}).")
            all_doy_files.append(doy_files)

        band_files_in_tile = list(itertools.chain.from_iterable(band_files_in_tile))
        if len(band_files_in_tile) == 0:
            raise ValueError(f"no candidate files found for tile ({deg_tile}) and band ({band}) "
                             f"in basedir ({base_indir})")

    all_band_files = sorted(list(itertools.chain.from_iterable(all_band_files)))
    all_doy_files = sorted(list(itertools.chain.from_iterable(all_doy_files)))
    cnt_bands = len(all_band_files)
    cnt_doys = len(all_doy_files)
    if cnt_bands != cnt_doys:
        raise ValueError(
            f"cnt_bands ({cnt_bands}) != cnt_doys ({cnt_doys}), for utm_tiles in dir: {base_indir}")

    # sort and ensure the interval is matched
    for i in range(0, cnt_bands):
        # xxx.CF_1_Month.10m.2019.04.B02.tif
        band = file_util.get_filename_in_path(all_band_files[i])
        parts = band.split('.')
        band_prefix = parts[:-2]  # prefix -> xxx.CF_1_Month.10m.2019.04

        # TMP_CODE
        # if "20m" in band:
        #   band_prefix = parts[:-3]

        doy = file_util.get_filename_in_path(all_doy_files[i])
        parts = doy.split('.')
        doy_prefix = parts[:-2]  # prefix -> xxx.CF_1_Month.10m.2019.04

        # TMP_CODE
        # if "20m" in band:
        #   doy_prefix = parts[:-3]

        if band_prefix != doy_prefix:
            raise ValueError(f"band_prefix ({band_prefix}) != doy_prefix ({doy_prefix}), band: {band}, doy: {doy}")
    return all_band_files, all_doy_files


def get_interval_doy_dict(sat: Satellite, doy_dict, outdir, deg_tile, deg_tile_shp, resolution,
                          batch_size_in_height=None, batch_size_in_width=None):
    """ return a dict:
        key: interval ($year.$interval)
        value: doy_dict
                    key: batch_idx
                    value: df_doy
    """
    i = 1
    interval_doy_df_dict = {}
    cnt = len(doy_dict)
    for key, value in doy_dict.items():
        suffix = key  # 2019.04
        logger.info(f"_get_interval_doy_dict, suffix {i}/{cnt}: {suffix}")
        doy_files = value  # get corresponding doy files, this contains duplicated doy files for different bands
        with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
            # clip doy files, only once in root process
            # additional tag values used to determine different messages in the same rank
            add_tag = mpi_util.gen_int_from_text("doy_img_space")
            if rank == ROOT:
                exp = False
                exp_msg = None
                try:
                    logger.info(f"do_tiling_with_meta_output, clip band_files by shp: {deg_tile_shp}")
                    tmp_deg_doys = []
                    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
                    for doy_file in doy_files:
                        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % doy_file)
                        tmp_deg_doy_outfile = "%s/%s" % (tmp_dirname, os.path.basename(doy_file))
                        if tmp_deg_doy_outfile in tmp_deg_doys:  # skip duplicated doys across bands
                            continue
                        geo_proj_shp_ext.do(doy_file, resolution, deg_tile_shp, tmp_deg_doy_outfile)
                        tmp_deg_doys.append(tmp_deg_doy_outfile)
                    logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_doys)
                    doy_img_space = ImgSpace(sat, tmp_deg_doys)
                except Exception as e:
                    logger.exception(e)
                    exp = True
                    exp_msg = e
            else:
                exp = None
                exp_msg = None
            exp = comm.bcast(exp, root=ROOT)
            exp_msg = comm.bcast(exp_msg, root=ROOT)
            if exp:
                raise exp_msg

            if rank == ROOT:
                # send to other processes
                for i_rank in range(1, rank_size):
                    logger.debug(f"rank {rank}/{rank_size}, clip finished, send doy_img_space to rank {i_rank}")
                    req = comm.isend(doy_img_space, dest=i_rank, tag=i_rank + add_tag)  # nonblocking send
                    req.wait()
            else:
                logger.debug(f"rank {rank}/{rank_size}, recv waiting for doy_img_space...")
                doy_img_space = comm.recv(source=ROOT, tag=rank + add_tag)  # blocking recv

            # ==================== read basic info, prepare for mpi running
            info = doy_img_space.info
            if batch_size_in_height is None:
                batch_size_in_height = info.height
            if batch_size_in_width is None:
                batch_size_in_width = info.width

            # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
            n_batch_height = math.ceil(info.height / batch_size_in_height)
            n_batch_width = math.ceil(info.width / batch_size_in_width)  # number of batches
            n_batch = n_batch_height * n_batch_width  # number of batches

            logger.debug(f"_get_interval_doy_dict, send_recv_img_space_x_arr for doy imgs, suffix {i}/{cnt}: {suffix}")
            doy_df_dict = mpi_util.send_recv_img_space_x_arr(doy_img_space, info.width, info.height,
                                                             batch_size_in_height, batch_size_in_width,
                                                             n_batch, n_batch_height, n_batch_width, rank_size,
                                                             tag_str="deg_doy")
            interval_doy_df_dict[suffix] = doy_df_dict
        i += 1
    return interval_doy_df_dict


def _filter_bands_doys(tmp_band_files, tmp_doy_files, sat: Satellite, base_outdir,
                       deg_tile: str, comp_rule=None, with_overwrite=False, with_individual_meta=False):
    # ----------------------------------- skip band files and doy files when already processed
    logger.info("filter band_files and doy_files ...")
    comp_img_util = CompImgUtil(sat)
    # HLS.C30.S23W059.CF_1_Week.2021.16.Nnir.tif
    if sat == Satellite.HLS:
        basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}"
    else:
        basename = f"{sat.name}.{deg_tile}"
    all_band_files = []
    all_doy_files = []
    outdir = f"{base_outdir}/{deg_tile}/{comp_rule}"
    for bandfile, doyfile in zip(tmp_band_files, tmp_doy_files):
        filename = file_util.get_filename_in_path(bandfile)
        suffix, interval_str, meta_suffix = comp_img_util.parse_comp_interval_suffix(filename)
        outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(outdir, basename, suffix,
                                                                                       with_individual_meta)
        if not with_overwrite and file_util.exists(meta_granule) and file_util.exists(meta_idx) \
                and file_util.exists(meta_doy) and file_util.exists(outfile):
            logger.warning(
                f"rank {rank}/{rank_size}, all meta file found, skip this comp_suffix: {meta_suffix}, outfile: {outfile}")
            continue
        else:
            all_band_files.append(bandfile)
            all_doy_files.append(doyfile)

    return basename, all_band_files, all_doy_files


def do(sat: Satellite, base_indir, base_outdir, deg_tile: str, deg_tile_shp, utm_tiles, band_list, resolution, vi=None,
       freq_sub_dirname=None, with_overwrite=False, batch_size_in_height=None, batch_size_in_width=None):
    if vi is None:
        raise ValueError("vi band must be specified for VI-based degree tiling")
    deg_tile = deg_tile.upper()
    # ----------------------------------- find all candidate for all bands and doy
    logger.info("find all candidate for all bands and doy")
    tmp_band_files, tmp_doy_files = get_band_doy_files(sat=sat, band_list=band_list,
                                                       utm_tiles=utm_tiles, base_indir=base_indir,
                                                       comp_rule=freq_sub_dirname, deg_tile=deg_tile)

    # ----------------------------------- skip band files and doy files when already processed
    basename, all_band_files, all_doy_files = _filter_bands_doys(tmp_band_files, tmp_doy_files, sat, base_outdir,
                                                                 deg_tile, freq_sub_dirname, with_overwrite)

    if len(all_band_files) == 0:
        logger.warning("all_band_files is empty after filtering, all should have been processed earlier.")
        return

    comp_img_util = CompImgUtil(sat)
    # ----------------------------------- comp_interval_suffix_set for group
    suffix_list = []
    interval_list = []  # $year.$interval for doy images
    suffix_vi_set = set()  # only use vi band for composite and meta outputs
    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        # HLS.C30.T22KFV.CF_1_Week.2021.02.Red.tif

        suffix, interval_str, comp_interval_suffix = comp_img_util.parse_comp_interval_suffix(filename)
        suffix_list.append(suffix)
        interval_list.append(interval_str)  # year.interval -> 2019.04
        suffix_vi_set.add(f"{comp_interval_suffix}.{vi}.tif")  # suffix -> CF_1_Month.10m.2019.04.B08.tif

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['interval'] = interval_list
    df['band_file'] = all_band_files
    # group by suffix
    band_dict = df.groupby('suffix')['band_file'].apply(list).to_dict()
    outdir = f"{base_outdir}/{deg_tile}/{freq_sub_dirname}"
    file_util.mkdir(outdir)

    example_file = all_band_files[0]
    info = ImgBasicInfo(example_file)
    if sat == Satellite.S2:
        comp_freq = comp_util.get_composite_frequency_by_str(freq_sub_dirname.split('.')[0])  # 1m.10m
    elif sat == Satellite.HLS or sat == Satellite.L8:
        comp_freq = CompositeFrequency(freq_sub_dirname)  # CF_1_Week
    else:
        raise ValueError(f"unknown sat: {sat}")

    invalid_data = [info.nodata] if info.nodata is not None else []
    composite = MedianComposite(comp_freq, invalid_data=invalid_data)

    # ----------------------------------- read doy files only once into memory
    logger.info("read all doy files")
    df['doy_file'] = all_doy_files
    # for doy images, we group by interval suffix, because the same year/interval has the same doy for different bands
    # to ensure the exact same order of doys with bands, we use a list, which contains duplicated file paths
    doy_dict = df.groupby('interval')['doy_file'].apply(list).to_dict()
    interval_doy_df_dict = get_interval_doy_dict(sat, doy_dict, outdir, deg_tile, deg_tile_shp, resolution,
                                                 batch_size_in_height, batch_size_in_width)

    # ----------------------------------- median composite with NIR to get meta idx/utm list
    logger.info("do_tiling_with_meta_output starting...")
    i = 0
    cnt = len(band_dict)
    for key, value in band_dict.items():
        i += 1
        suffix = key
        if suffix not in suffix_vi_set:
            # only use vi band for composite and meta outputs, vi suffix -> CF_1_Month.10m.2019.04.B08.tif
            continue
        parts = suffix.split(".")
        meta_suffix = '.'.join(parts[:-2])  # meta suffix -> CF_1_Month.10m.2019.04
        band_files = value
        # interval = '.'.join(parts[2:4])  # interval -> 2019.04
        new_parts = meta_suffix.split(".")
        interval = '.'.join(new_parts[-2:])  # interval -> 2019.04
        doy_df_dict = interval_doy_df_dict[interval]  # get corresponding doy dict of df

        logger.info(f"{i}/{cnt}, do_tiling_with_meta_output, meta_suffix: {meta_suffix}")
        outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(outdir, basename, suffix)
        if not with_overwrite and file_util.exists(meta_granule) and file_util.exists(meta_idx) \
                and file_util.exists(meta_doy) and file_util.exists(outfile):
            logger.warning(f"all meta file found, meta_idx: {meta_idx}, skip this comp_suffix: {meta_suffix}")
            continue

        do_tiling_with_meta_output(sat, band_files, doy_df_dict, deg_tile_shp,
                                   outfile, meta_granule, meta_idx, meta_doy, resolution,
                                   composite, with_overwrite, batch_size_in_height,
                                   batch_size_in_width)

    # ----------------------------------- composite with meta idx
    logger.info("do_tiling_with_meta_idx starting...")
    i = 0
    cnt = len(band_dict) - len(suffix_vi_set)
    composite = MetaComposite(comp_freq, invalid_data=invalid_data)
    for key, value in band_dict.items():
        # CF_1_Month.10m.2019.04.B02.tif
        suffix = key
        if suffix in suffix_vi_set:  # already done in step-1
            continue
        i += 1
        band_files = value
        outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(outdir, basename, suffix)
        logger.info(f"{i}/{cnt}, do_tiling_with_meta_idx, all files cnt for tile ({deg_tile}) "
                    f"and suffix ({suffix}): {len(band_files)}")
        do_tiling_with_meta_idx(sat, band_files, deg_tile_shp, meta_idx, meta_granule, outfile,
                                composite, resolution, with_overwrite, batch_size_in_height, batch_size_in_width)


def do_tiling_with_meta_output(sat: Satellite, band_files, doy_df_dict, tile_shp,
                               outfile, meta_granule_outfile, meta_idx_outfile, meta_doy_outfile, resolution,
                               composite: Composite, with_overwrite=False,
                               batch_size_in_height=None,
                               batch_size_in_width=None):
    if not with_overwrite and file_util.exists(outfile) \
            and file_util.exists(meta_granule_outfile) \
            and file_util.exists(meta_doy_outfile) \
            and file_util.exists(meta_idx_outfile):
        logger.warning("outfile (%s) exists, skip." % outfile)
        return

    file_util.mkdir_for_file(outfile)
    file_util.mkdir_for_file(meta_granule_outfile)
    file_util.mkdir_for_file(meta_idx_outfile)
    file_util.mkdir_for_file(meta_doy_outfile)

    band_files = sorted(band_files)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        # additional tag values used to determine different messages in the same rank
        add_tag = mpi_util.gen_int_from_text("band_img_space")
        if rank == ROOT:
            tmp_deg_bands = []
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
            exp = False
            exp_msg = None
            try:
                for band_file in band_files:
                    logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % band_file)
                    tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(band_file))
                    geo_proj_shp_ext.do(band_file, resolution, tile_shp, tmp_deg_outfile)
                    tmp_deg_bands.append(tmp_deg_outfile)
                logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
                deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

                # write meta utm list as a csv file
                logger.debug("do_tiling_with_meta_output, write meta to file: %s" % meta_granule_outfile)
                with open(meta_granule_outfile, 'w') as file:
                    file.write("idx,utm")
                    file.write('\n')
                    meta_utms = deg_img_space.read_utms_list()
                    for meta in meta_utms:
                        file.write(repr(meta))
                        file.write('\n')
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
            # for band_file in band_files:
            #     logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % band_file)
            #     tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(band_file))
            #     geo_proj_shp_ext.do(band_file, resolution, tile_shp, tmp_deg_outfile)
            #     tmp_deg_bands.append(tmp_deg_outfile)
            # logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
            # deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

            # # write meta utm list as a csv file
            # logger.debug("do_tiling_with_meta_output, write meta to file: %s" % meta_granule_outfile)
            # with open(meta_granule_outfile, 'w') as file:
            #     file.write("idx,utm")
            #     file.write('\n')
            #     meta_utms = deg_img_space.read_utms_list()
            #     for meta in meta_utms:
            #         file.write(repr(meta))
            #         file.write('\n')

            # send to other processes
            for i_rank in range(1, rank_size):
                logger.debug(f"rank {rank}/{rank_size}, clip finished, send img_space to rank {i_rank}")
                # COMM.send(df_dict, dest=i)
                req = comm.isend(deg_img_space, dest=i_rank, tag=i_rank + add_tag)  # nonblocking send, with a specific tag
                req.wait()
        else:
            logger.debug(f"rank {rank}/{rank_size}, recv waiting for img_space...")
            deg_img_space = comm.recv(source=ROOT, tag=rank + add_tag)  # blocking recv

        _core_with_meta_output(deg_img_space, doy_df_dict,
                               meta_idx_outfile, meta_doy_outfile, outfile,
                               batch_size_in_height, batch_size_in_width, composite, with_overwrite)


def _core_with_meta_output(img_space: DegTilingImgSpace, doy_df_dict: dict,
                           meta_idx_out_tif=None, meta_doy_out_tif=None, comp_out_tif=None,
                           batch_size_in_height=None, batch_size_in_width=None, composite=None,
                           with_overwrite=False):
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
    val_tup_list, idx_tup_list, doy_tup_list = _comp_batch(img_space, doy_df_dict, batch_idx_in_rank,
                                                           batch_size_in_height, batch_size_in_width,
                                                           n_batch, n_batch_height, n_batch_width,
                                                           rank_size, composite)

    # gathers data in root rank, send data as a tuple
    if not with_overwrite and file_util.exists(meta_idx_out_tif):
        logger.warning(f"meta_idx_out_tif exits and skip: {meta_idx_out_tif}")
    else:
        send_obj = (rank, idx_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, meta_idx_out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(meta_doy_out_tif):
        logger.warning(f"meta_doy_out_tif exits and skip: {meta_doy_out_tif}")
    else:
        send_obj = (rank, doy_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, meta_doy_out_tif, height=info.height, width=info.width,
                                  geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)

    if not with_overwrite and file_util.exists(comp_out_tif):
        logger.warning(f"comp_out_tif exits and skip: {comp_out_tif}")
    else:
        send_obj = (rank, val_tup_list)
        mpi_util.gather_and_write(send_obj, ROOT, comp_out_tif, height=info.height, width=info.width, geos=info.geos,
                                  proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _comp_batch(img_space: DegTilingImgSpace, doy_df_dict: dict,
                batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                n_batch, n_batch_height, n_batch_width, rank_cnt,
                composite):
    # image space for bands
    info = img_space.info
    width = info.width
    height = info.height
    logger.debug("_comp_batch, send_recv_img_space_x_arr for band imgs")
    input_df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                       batch_size_in_height, batch_size_in_width,
                                                       n_batch, n_batch_height, n_batch_width, rank_cnt,
                                                       check_dtype=False,
                                                       tag_str="mpi_deg_tiling_comp_vi")  # temporal setting, no check dtype for degre tiling
    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    res_comp_doy_tup_list = []  # composite metadata of doy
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
        logger.debug("_composite_in_batch, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))
        # input
        df_input = input_df_dict[idx.idx]  # get the df for current batch idx
        # df_input = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ini_rows = len(df_input)

        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # initial index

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

        # retrieve DOY from idx (copy so shared doy_df_dict is not mutated across bands)
        df_doy = doy_df_dict[idx.idx].copy()
        utm_idx_list = df_doy.columns.values  # the utm idx list is the same as the columns of df_doy [0, 1, ...]
        df_doy['utm_idx'] = restored_comp_idx  # composite utm idx
        df_doy['doy'] = const.Int16_NoData  # initial composite doys as nodata
        for utm_idx in utm_idx_list:  # get corresponding utm doy according to the utm idx
            df_doy.loc[df_doy['utm_idx'] == utm_idx, 'doy'] = df_doy.loc[df_doy['utm_idx'] == utm_idx, utm_idx]
        tmp_comp_doy = df_doy['doy'].values
        tmp_comp_doy_2d = np.reshape(tmp_comp_doy, (ysize, xsize))
        res_comp_doy_tup_list.append((idx.idx, xoff, yoff, tmp_comp_doy_2d))

    return res_comp_val_tup_list, res_comp_idx_tup_list, res_comp_doy_tup_list


def do_tiling_with_meta_idx(sat: Satellite, infiles, tile_shp, meta_idx_file, meta_granule_file, outfile,
                            composite: MetaComposite, resolution, with_overwrite=False,
                            batch_size_in_height=None,
                            batch_size_in_width=None):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile (%s) exists, skip." % outfile)
        return
    file_util.mkdir_for_file(outfile)

    infiles = sorted(infiles)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_clipped_file_list = []
        logger.debug("do_tiling_with_meta_idx, geo_proj_shp_ext infiles... infile: %s" % infiles)
        for infile in infiles:
            logger.debug("do_tiling_with_meta_idx, geo_proj_shp_ext infile (%s) by shp..." % infile)
            tmp_clipped_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_clipped_outfile)
            tmp_clipped_file_list.append(tmp_clipped_outfile)

        logger.debug("do_tiling_with_meta_idx, mosaic clipped infiles: %s" % tmp_clipped_file_list)

        img_space = DegTilingImgSpace(sat, tmp_clipped_file_list)

        # check the consistency of meta_granules in case with_sort might only be used either in basic or meta composite
        # the idx/cur_files should be exactly the same, otherwise, the vi-based composite would result in errors for
        # non-vi bands
        logger.info("check consistency of meta_granules of basic/meta comp")
        cur_meta_granules = img_space.read_utms_list()
        cnt_candidate = len(infiles)
        if cnt_candidate != len(cur_meta_granules):
            raise ValueError(f"cnt of meta_granules in meta_comp ({len(cur_meta_granules)}) != the cnt of "
                             f"meta_granules in basic_comp ({cnt_candidate})")
        df_meta_granules = pd.read_csv(meta_granule_file)
        df_meta_granules.columns = df_meta_granules.columns.str.replace(' ', '')  # remove whitespaces in column names
        basic_meta_granules = df_meta_granules["utm"].values.tolist()
        for k in range(0, cnt_candidate):
            cur_granule = cur_meta_granules[k].utm.strip()
            basic_granule = basic_meta_granules[k].strip()
            if cur_granule != basic_granule:
                raise ValueError(f"cur_granule ({cur_granule}) != basic_granule ({basic_granule}) for idx: {k}, please "
                                 f"check the consistency of img_space.cur_files, sort might be used in basic/meta comp")

        _mpi_band_meta_comp._core_do(img_space, outfile, meta_idx_file,
                                     batch_size_in_height, batch_size_in_width, composite,
                                     with_overwrite=with_overwrite)


def do_parallel(sat, csv_file, base_indir, base_outdir, vi, composite_rule, deg_tile, band_list, indir_shps, resolution,
                with_overwrite=False,
                batch_size_in_height=None, batch_size_in_width=None):
    tile_dict = gen_tile_dict(csv_file)
    deg_tile = deg_tile.upper()
    utm_tiles = tile_dict[deg_tile]
    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    do(sat, base_indir, base_outdir, deg_tile, deg_tile_shp, utm_tiles, band_list, resolution,
       vi=vi, freq_sub_dirname=composite_rule, with_overwrite=with_overwrite,
       batch_size_in_height=batch_size_in_height, batch_size_in_width=batch_size_in_width)
