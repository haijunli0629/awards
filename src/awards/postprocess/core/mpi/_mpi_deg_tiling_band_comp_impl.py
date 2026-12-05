#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import itertools
import logging
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.basic_process import clip_by_shp
from awards.common import const
from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.common.img import DegTilingImgSpace
from awards.composite.core.mpi import _mpi_band as core_mpi_band, _mpi_band_meta_comp
from awards.composite.core.strategy import Composite, MedianComposite, MetaComposite
from awards.util import args_util, comp_util, file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0

"""
degree tiling by composite implementation
for example: for overlapping pixels from different UTM tiles in a degree tile, we use the median value as the final
composite value, thus the corresponding UTM tile will be the metadata index for the pixel
1. clip utm tiles by degree shp
2. median-NIR composite to get meta idx
3. meta-composite to retrieve values from utm tiles
"""


def _core_do_tiling_with_meta_output(img_space: DegTilingImgSpace,
                                     meta_idx_out_tif=None,
                                     comp_out_tif=None,
                                     batch_size_in_height=None,
                                     batch_size_in_width=None,
                                     composite=None):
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
    comp_val_tup_list, comp_idx_tup_list = _comp_batch_with_meta_output(img_space, batch_idx_in_rank,
                                                                        batch_size_in_height,
                                                                        batch_size_in_width,
                                                                        n_batch, n_batch_height,
                                                                        n_batch_width, rank_size,
                                                                        composite)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, comp_idx_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, meta_idx_out_tif, height=info.height,
                              width=info.width, geos=info.geos, proj=info.proj,
                              gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)

    send_obj = (rank, comp_val_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, comp_out_tif,
                              height=info.height, width=info.width, geos=info.geos, proj=info.proj,
                              gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _comp_batch_with_meta_output(img_space: DegTilingImgSpace,
                                 batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                 n_batch, n_batch_height, n_batch_width, rank_cnt,
                                 composite):
    info = img_space.info
    width = info.width
    height = info.height

    input_df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height, batch_size_in_height,
                                                       batch_size_in_width,
                                                       n_batch, n_batch_height, n_batch_width, rank_cnt,
                                                       check_dtype=False, tag_str="deg_comp")

    res_comp_val_tup_list = []
    res_comp_idx_tup_list = []  # composite metadata of idx
    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"_composite_in_batch, rank {rank}/{rank_size}, {batch_idx_in_rank}")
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

        df_input = core_mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input.index  # initial index

        # cal median vi and corresponding idx of safes list @see CompositeMetaSafe
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, nodata=info.nodata, dtype=info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

        # restore idx
        restored_comp_idx = rf_util.restore_pred(ini_rows, tmp_comp_idx, arr_input_idx,
                                                 nodata=const.Int16_NoData, dtype=np.int16)
        tmp_comp_idx_2d = np.reshape(restored_comp_idx, (ysize, xsize))
        res_comp_idx_tup_list.append((idx.idx, xoff, yoff, tmp_comp_idx_2d))

    return res_comp_val_tup_list, res_comp_idx_tup_list


def do_tiling_with_meta_output(infiles, tile_shp, outfile, meta_utms_outfile, meta_idx_outfile,
                               composite: Composite, with_overwrite=False,
                               batch_size_in_height=None,
                               batch_size_in_width=None,
                               sat: Satellite = Satellite.S2):
    if not with_overwrite and file_util.exists(outfile) \
            and file_util.exists(meta_utms_outfile) \
            and file_util.exists(meta_idx_outfile):
        logger.warning("outfile (%s) exists, skipping..." % outfile)
        return True

    file_util.mkdir_for_file(outfile)
    file_util.mkdir_for_file(meta_utms_outfile)
    file_util.mkdir_for_file(meta_idx_outfile)

    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_clipped_file_list = []
        logger.info("do_tiling_with_meta_output, clip infiles by shp... infile: %s" % infiles)
        for infile in infiles:
            logger.debug("do_tiling_with_meta_output, clip infile (%s) by shp..." % infile)
            tmp_clipped_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            clip_by_shp.do(infile, tile_shp, tmp_clipped_outfile)
            tmp_clipped_file_list.append(tmp_clipped_outfile)

        logger.debug("do_tiling_with_meta_output, mosaic clipped infiles: %s" % tmp_clipped_file_list)

        img_space = DegTilingImgSpace(sat, tmp_clipped_file_list)

        if rank == ROOT:
            logger.info("do_tiling_with_meta_output, write meta to file: %s" % meta_utms_outfile)
            with open(meta_utms_outfile, 'w') as file:
                file.write("idx,utm")
                file.write('\n')
                meta_utms = img_space.read_utms_list()
                for meta in meta_utms:
                    file.write(repr(meta))
                    file.write('\n')

        _core_do_tiling_with_meta_output(img_space, meta_idx_outfile, outfile,
                                         batch_size_in_height, batch_size_in_width, composite)
    return True


def do_tiling_with_meta_idx(infiles, tile_shp, meta_idx_file, outfile,
                            composite: MetaComposite, with_overwrite=False,
                            batch_size_in_height=None,
                            batch_size_in_width=None,
                            nodata=const.Zero,
                            sat: Satellite = Satellite.S2):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile (%s) exists, skipping..." % outfile)
        return True
    file_util.mkdir_for_file(outfile)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_clipped_file_list = []
        logger.info("do_tiling_with_meta_idx, clip infiles by shp... infile: %s" % infiles)
        for infile in infiles:
            logger.debug("do_tiling_with_meta_idx, clip infile (%s) by shp..." % infile)
            tmp_clipped_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            clip_by_shp.do(infile, tile_shp, tmp_clipped_outfile)
            tmp_clipped_file_list.append(tmp_clipped_outfile)

        logger.debug("do_tiling_with_meta_idx, mosaic clipped infiles: %s" % tmp_clipped_file_list)

        img_space = DegTilingImgSpace(sat, tmp_clipped_file_list)
        _mpi_band_meta_comp._core_do(img_space, outfile, meta_idx_file,
                                     batch_size_in_height, batch_size_in_width, composite,
                                     with_overwrite=with_overwrite)
    return True


def do(base_indir, base_outdir,
       deg_tile: str,
       deg_tile_shp,
       utm_tiles,
       band,
       composite_rule="1m.10m",
       with_overwrite=False,
       batch_size_in_height=None,
       batch_size_in_width=None,
       nodata=const.Zero):
    deg_tile = deg_tile.upper()
    all_files = []
    suffix_list = []
    for tile in utm_tiles:
        indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
        if not file_util.exists(indir):
            logger.warning("indir (%s) not exists, the tile (%s) might not be downloaded, skipping..." % (indir, tile))
            continue
        # list files by band name, containing time-series images
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        band_suffix = ".%s.tif" % band
        files = file_util.list_files(indir, band_suffix, recursive=False)
        if len(files) == 0:
            logger.warning("no files found for deg_tile (%s) by band suffix (%s) in dir (%s), skipping..." %
                           (deg_tile, band_suffix, indir))
            continue

        all_files.append(files)

    all_band_files = list(itertools.chain.from_iterable(all_files))
    all_cnt = len(all_band_files)
    if all_cnt == 0:
        logger.error("no candidate files found for tile (%s) and band (%s), return..." % (deg_tile, band))
        return False

    comp_interval_suffix_set = set()
    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        parts = filename.split('.')
        suffix = parts[1:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix_list.append(".".join(suffix))
        n = len(parts)
        comp_interval_suffix = ".".join(parts[1:n - 2])  # suffix -> CF_1_Month.10m.2019.04
        comp_interval_suffix_set.add(f"{comp_interval_suffix}.{band}.tif")  # suffix -> CF_1_Month.10m.2019.04.B08.tif

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_band_files
    # group by suffix
    cur_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    outdir = "%s/%s/%s" % (base_outdir, deg_tile, composite_rule)
    file_util.mkdir(outdir)

    example_file = all_band_files[0]
    info = ImgBasicInfo(example_file)
    comp_freq = comp_util.get_composite_frequency_by_str(composite_rule.split('.')[0])  # 1m.10m
    invalid_data = [info.nodata] if info.nodata is not None else [nodata]
    composite = MedianComposite(comp_freq, invalid_data=invalid_data)

    # ---------- median composite with NIR to get meta idx/utm list
    success = True
    for key, value in cur_dict.items():
        # CF_1_Month.10m.2019.04.B02.tif
        # vi suffix -> CF_1_Month.10m.2019.04.B08.tif
        # meta suffix -> CF_1_Month.10m.2019.04
        suffix = key
        if suffix not in comp_interval_suffix_set:
            continue

        meta_suffix = '.'.join(suffix.split(".")[:-2])
        files = value
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        meta_utms_outfile = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_UTM_LIST}.csv"
        meta_idx_outfile = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_IDX}.tif"
        logger.info(f"tiling with meta, meta_suffix: {meta_suffix}")
        success &= do_tiling_with_meta_output(files, deg_tile_shp, outfile, meta_utms_outfile, meta_idx_outfile,
                                              composite, with_overwrite, batch_size_in_height, batch_size_in_width)

    composite = MetaComposite(comp_freq, invalid_data=invalid_data)
    for key, value in cur_dict.items():
        # CF_1_Month.10m.2019.04.B02.tif
        suffix = key
        files = value
        meta_suffix = '.'.join(suffix.split(".")[:-2])
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        meta_idx_file = f"{outdir}/{deg_tile}.{meta_suffix}.{const.STR_META_IDX}.tif"
        logger.info("all files cnt for tile (%s) and suffix (%s): %s" % (deg_tile, suffix, len(files)))
        success &= do_tiling_with_meta_idx(files, deg_tile_shp, meta_idx_file, outfile,
                                           composite, with_overwrite, batch_size_in_height, batch_size_in_width,
                                           nodata)
        logger.info("done, tile (%s) and suffix (%s)" % (deg_tile, suffix))

    return success


def main():
    parser = argparse.ArgumentParser(description="tiling to degree tile for single band")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-deg_tile",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument("-utm_tiles",
                        "--utm_tiles",
                        nargs='+',
                        required=True,
                        help="utm tiles used to fit the degree tile")
    parser.add_argument("-shp",
                        "--shapefile",
                        required=True,
                        help="degree tile shapefile")
    parser.add_argument("-b",
                        "--band",
                        required=True,
                        help="band name, for example: B02")
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    deg_tile = args.deg_tile
    utm_tiles = args.utm_tiles
    shapefile = args.shapefile
    rule = args.rule
    with_overwrite = args.with_overwrite
    band = args.band
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width

    if rule is None:
        rule = "1m.10m"

    do(indir, outdir, deg_tile, shapefile, utm_tiles, band, rule, with_overwrite,
       batch_size_in_height, batch_size_in_width)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
