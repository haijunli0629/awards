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

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.gdal_func import ImgBasicInfo
from awards.composite.core.strategy import MedianComposite, MetaComposite
from awards.postprocess.core.mpi import _mpi_deg_tiling_band_comp_impl
from awards.util import comp_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def do(base_indir, base_outdir,
       deg_tile: str,
       deg_tile_shp,
       utm_tiles,
       band_list,
       vi=None,
       composite_rule="1m.10m",
       with_overwrite=False,
       batch_size_in_height=None, batch_size_in_width=None):
    if vi is None:
        raise ValueError("vi band must be specified for VI-based degree tiling")
    deg_tile = deg_tile.upper()
    all_files = []
    suffix_list = []
    # find all candidate for all bands
    for band in band_list:
        cur_files = []
        for tile in utm_tiles:
            indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
            if not file_util.exists(indir):
                logger.warning("indir (%s) not exists, the tile (%s) might not be downloaded, skipping..." %
                               (indir, tile))
                continue
            # list files by band name, containing time-series images
            # 51TYN.CF_1_Month.10m.2019.04.B02.tif
            band_suffix = ".%s.tif" % band
            files = file_util.list_files(indir, band_suffix, recursive=False)
            if len(files) == 0:
                logger.warning("no files found for deg_tile (%s) by band suffix (%s) in dir (%s), skipping..." %
                               (deg_tile, band_suffix, indir))
                continue

            all_files.append(files)  # all bands
            cur_files.append(files)  # current band

        cur_band_files = list(itertools.chain.from_iterable(cur_files))
        if len(cur_band_files) == 0:
            logger.error("no candidate files found for tile (%s) and band (%s), return..." % (deg_tile, band))
            return

    all_band_files = list(itertools.chain.from_iterable(all_files))
    if len(all_band_files) == 0:
        logger.error("no candidate files found for tile (%s), return..." % deg_tile)
        return
    comp_interval_suffix_set = set()
    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        parts = filename.split('.')
        suffix = parts[1:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix_list.append(".".join(suffix))
        n = len(parts)
        tmp_parts = parts[1:n - 2]  # suffix -> CF_1_Month.10m.2019.04
        comp_interval_suffix = '.'.join(tmp_parts)
        comp_interval_suffix_set.add(f"{comp_interval_suffix}.{vi}.tif")  # suffix -> CF_1_Month.10m.2019.04.B08.tif

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_band_files
    # group by suffix
    files_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    outdir = "%s/%s/%s" % (base_outdir, deg_tile, composite_rule)
    file_util.mkdir(outdir)

    example_file = all_band_files[0]
    info = ImgBasicInfo(example_file)
    comp_freq = comp_util.get_composite_frequency_by_str(composite_rule.split('.')[0])  # 1m.10m
    invalid_data = [info.nodata] if info.nodata is not None else []
    composite = MedianComposite(comp_freq, invalid_data=invalid_data)

    # ---------- median composite with NIR to get meta idx/utm list
    logger.info("do_tiling_with_meta_output starting...")
    i = 0
    cnt = len(comp_interval_suffix_set)
    for key, value in files_dict.items():
        # CF_1_Month.10m.2019.04.B02.tif
        # vi suffix -> CF_1_Month.10m.2019.04.B08.tif
        # meta suffix -> CF_1_Month.10m.2019.04
        suffix = key
        if suffix not in comp_interval_suffix_set:
            continue
        i += 1
        meta_suffix = '.'.join(suffix.split(".")[:-2])
        files = value
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        meta_utms_outfile = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_UTM_LIST}.csv"
        meta_idx_outfile = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_IDX}.tif"
        logger.debug(f"{i}/{cnt}, do_tiling_with_meta_output, meta_suffix: {meta_suffix}")
        _mpi_deg_tiling_band_comp_impl.do_tiling_with_meta_output(files, deg_tile_shp,
                                                                  outfile, meta_utms_outfile, meta_idx_outfile,
                                                                  composite, with_overwrite,
                                                                  batch_size_in_height, batch_size_in_width)

    logger.info("do_tiling_with_meta_idx starting...")
    i = 0
    cnt = len(files_dict) - len(comp_interval_suffix_set)
    composite = MetaComposite(comp_freq, invalid_data=invalid_data)
    for key, value in files_dict.items():
        # CF_1_Month.10m.2019.04.B02.tif
        suffix = key
        if suffix in comp_interval_suffix_set:  # already done in step-1
            continue
        i += 1
        files = value
        meta_suffix = '.'.join(suffix.split(".")[:-2])
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        meta_idx_file = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_IDX}.tif"
        logger.debug(f"{i}/{cnt}, do_tiling_with_meta_idx, all files cnt for tile ({deg_tile}) "
                     f"and suffix ({suffix}): {len(files)}")
        _mpi_deg_tiling_band_comp_impl.do_tiling_with_meta_idx(files, deg_tile_shp, meta_idx_file, outfile,
                                                               composite, with_overwrite,
                                                               batch_size_in_height, batch_size_in_width)
