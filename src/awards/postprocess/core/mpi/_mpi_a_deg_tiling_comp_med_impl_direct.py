#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import logging

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.composite.core.strategy import CompositeFrequency, MedianComposite
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_vi_impl_direct
from awards.util import comp_util, file_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0

"""
degree tiling by composite implementation
for example: for overlapping pixels from different UTM tiles in a degree tile, we use the median value directly as the 
final composite value
1. clip utm tiles by degree shp, for band and doy images both
2. median composite to retrieve values from utm tiles
"""


def do(sat: Satellite, base_indir, base_outdir, deg_tile: str, deg_tile_shp, utm_tiles, band_list, resolution,
       comp_rule=None, with_overwrite=False, batch_size_in_height=None, batch_size_in_width=None):
    deg_tile = deg_tile.upper()
    # ----------------------------------- find all candidate for all bands and doy
    basename = None
    all_band_files = None
    all_doy_files = None
    info = None

    if rank == ROOT:
        logger.info("root-op, find all candidate for all bands and doy")
        exp = False
        exp_msg = None
        try:
            tmp_band_files, tmp_doy_files = _mpi_a_deg_tiling_comp_vi_impl_direct. \
                get_band_doy_files(sat=sat,
                                   band_list=band_list,
                                   utm_tiles=utm_tiles,
                                   base_indir=base_indir,
                                   comp_rule=comp_rule,
                                   deg_tile=deg_tile,
                                   with_individual_meta=True)
            # ----------------------------------- skip band files and doy files when already processed
            basename, all_band_files, all_doy_files = _mpi_a_deg_tiling_comp_vi_impl_direct. \
                _filter_bands_doys(tmp_band_files, tmp_doy_files,
                                   sat,
                                   base_outdir,
                                   deg_tile,
                                   comp_rule,
                                   with_overwrite,
                                   with_individual_meta=True)
            if len(all_band_files) == 0:
                logger.warning("all_band_files is empty after filtering, all should have been processed earlier.")
                return

            example_file = all_band_files[0]
            info = ImgBasicInfo(example_file)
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

    basename = comm.bcast(basename, root=ROOT)
    all_band_files = comm.bcast(all_band_files, root=ROOT)
    all_doy_files = comm.bcast(all_doy_files, root=ROOT)
    info = comm.bcast(info, root=ROOT)

    if len(all_band_files) == 0:
        logger.warning("all_band_files is empty after filtering, all should have been processed earlier.")
        return

    comp_img_util = CompImgUtil(sat)
    # ----------------------------------- comp_interval_suffix_set for group
    suffix_list = []
    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        # HLS.C30.T22KFV.CF_1_Week.2021.02.Red.tif
        suffix, interval_str, comp_interval_suffix = comp_img_util.parse_comp_interval_suffix(filename)
        suffix_list.append(suffix)
    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['band_file'] = all_band_files
    # group by suffix
    band_dict = df.groupby('suffix')['band_file'].apply(list).to_dict()
    outdir = f"{base_outdir}/{deg_tile}/{comp_rule}"
    file_util.mkdir(outdir)

    if sat == Satellite.S2:
        comp_freq = comp_util.get_composite_frequency_by_str(comp_rule.split('.')[0])  # 1m.10m
    elif sat == Satellite.HLS or sat == Satellite.L8:
        comp_freq = CompositeFrequency(comp_rule)  # CF_1_Week
    else:
        raise ValueError(f"unknown sat: {sat}")

    composite = MedianComposite(comp_freq, invalid_data=[info.nodata])

    # ----------------------------------- read doy files only once into memory
    logger.info("read all doy files")
    df['doy_file'] = all_doy_files
    # for doy images, we group by suffix, because
    #  1. for vi-based composite the same year/interval has the same doy for different bands
    #  2. for simple median composite the same year/interval has the individual doy for different bands
    # to ensure the exact same order of doys with bands, we use a list, which contains duplicated file paths
    doy_dict = df.groupby('suffix')['doy_file'].apply(list).to_dict()

    # ----------------------------------- median composite
    logger.info("do_tiling_with_meta_output starting...")
    i = 0
    cnt = len(band_dict)
    for key, value in doy_dict.items():
        i += 1
        suffix = key  # CF_1_Month.10m.2019.04.B02.tif
        logger.info(f"{i}/{cnt}, do_tiling_with_meta_output, suffix: {suffix}")
        outfile, meta_idx, meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(
            outdir, basename, suffix, with_individual_meta=True)
        if not with_overwrite and file_util.exists(meta_granule) and file_util.exists(meta_idx) \
                and file_util.exists(meta_doy) and file_util.exists(outfile):
            logger.warning(f"all meta file found, meta_idx: {meta_idx}, skip suffix: {suffix}")
            continue

        tmp_dict = {key: value}
        try:
            interval_doy_df_dict = _mpi_a_deg_tiling_comp_vi_impl_direct.get_interval_doy_dict(sat, tmp_dict, outdir,
                                                                                               deg_tile,
                                                                                               deg_tile_shp, resolution,
                                                                                               batch_size_in_height,
                                                                                               batch_size_in_width)
            band_files = band_dict[suffix]
            doy_df_dict = interval_doy_df_dict[suffix]  # get corresponding doy dict of df
            _mpi_a_deg_tiling_comp_vi_impl_direct.do_tiling_with_meta_output(sat, band_files, doy_df_dict, deg_tile_shp,
                                                                             outfile, meta_granule, meta_idx,
                                                                             meta_doy, resolution, composite,
                                                                             with_overwrite,
                                                                             batch_size_in_height, batch_size_in_width)
        except Exception as e:
            logger.error(f"exception for key, value: {key}, {value}")
            logger.exception(e)  # continue


def do_parallel(sat, csv_file, base_indir, base_outdir, composite_rule, deg_tile, band_list, indir_shps, resolution,
                with_overwrite=False,
                batch_size_in_height=None, batch_size_in_width=None):
    tile_dict = None
    if rank == ROOT:
        tile_dict = _mpi_a_deg_tiling_comp_vi_impl_direct.gen_tile_dict(csv_file)
    tile_dict = comm.bcast(tile_dict, root=ROOT)

    deg_tile = deg_tile.upper()
    utm_tiles = tile_dict[deg_tile]
    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)
    do(sat, base_indir, base_outdir, deg_tile, deg_tile_shp, utm_tiles, band_list, resolution,
       composite_rule, with_overwrite,
       batch_size_in_height, batch_size_in_width)
