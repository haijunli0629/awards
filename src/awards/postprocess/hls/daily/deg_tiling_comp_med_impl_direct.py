#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import logging
import math
import os
import sys
import tempfile
from datetime import datetime

import numpy as np

from awards.basic_process import geo_proj_shp_ext
from awards.common import const
from awards.common.const import Satellite, Sensor
from awards.common.img import DegTilingImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import CompositeFrequency, MedianComposite
from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_vi_impl
from awards.util import args_util, file_util, mpi_util, rf_util
from awards.util.rs_file_util import HlsDirUtil

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="MPI - tiling to degree tile for all bands")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and utm tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="year")
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for degree tile shapefiles used to clip tif")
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
    parser.add_argument("-out_cnt",
                        "--out_count_of_files",
                        required=False,
                        type=int,
                        default=0,
                        help="target output count of files, if output files equals the count and not overwrite "
                             "this means all files have been processed and we could exit directly")
    parser.add_argument('-nd',
                        '--nodata_list',
                        nargs='+',
                        type=int,
                        help='nodata_list',
                        required=False)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resampling resolution (nearest method)")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_str_list(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    year = args.year
    deg_tile = args.deg_tile
    band_str_list = args.band_str_list
    indir_shps = args.indir_shps
    with_overwrite = args.with_overwrite
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    out_count_of_files = args.out_count_of_files
    nodata_list = args.nodata_list
    resolution = args.resolution

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    if nodata_list is None:
        nodata_list = [const.HLS_NO_DATA]

    direct_outdir = f"{outdir}/{deg_tile}"
    if file_util.exists(direct_outdir):
        files = file_util.list_files(direct_outdir, suffix=".tif", recursive=False)
        total_cnt_out = len(files)  # number of batches
        if not with_overwrite and total_cnt_out == out_count_of_files and out_count_of_files != 0:
            logger.warning(f"not overwrite and total_cnt_out == out_cnt_of_files ({total_cnt_out}), "
                           f"all should have done, exit.")
            return

    do_parallel(Satellite.HLS, year, csv_file, indir, outdir, deg_tile, band_str_list, indir_shps, resolution,
                nodata=nodata_list, with_overwrite=with_overwrite,
                batch_size_in_height=batch_size_in_height, batch_size_in_width=batch_size_in_width)


def do_tiling_with_meta_output(sat: Satellite, band_files, tile_shp, outfile, resolution,
                               batch_size_in_height=None, batch_size_in_width=None,
                               composite=None, with_overwrite=False):
    file_util.mkdir_for_file(outfile)

    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_deg_bands = []
        logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext...")
        for infile in band_files:
            logger.debug("do_tiling_with_meta_output, geo_proj_shp_ext band_files (%s) by shp..." % infile)
            tmp_deg_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            geo_proj_shp_ext.do(infile, resolution, tile_shp, tmp_deg_outfile)
            tmp_deg_bands.append(tmp_deg_outfile)
        logger.debug("do_tiling_with_meta_output, mosaic reprojected band_files: %s" % tmp_deg_bands)
        deg_img_space = DegTilingImgSpace(sat, tmp_deg_bands)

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

        batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size=1, rank=0)

        # ============== prediction with standard error, mpi running ==========
        val_tup_list = _comp_batch(deg_img_space, batch_idx_in_rank, batch_size_in_height, batch_size_in_width, composite)

        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"comp_out_tif exits and skip: {outfile}")
        else:
            mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width, geos=info.geos,
                                           proj=info.proj, gdal_dtype=info.gdal_dtype, nodata=info.nodata)


def _comp_batch(deg_img_space: DegTilingImgSpace, batch_idx_in_rank, batch_size_in_height,
                batch_size_in_width, composite):
    info = deg_img_space.info
    width = info.width
    height = info.height
    res_comp_val_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)

    # a list of BatchIdx2D
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("_composite_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        logger.info("read deg_img_space...")
        df_input = deg_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ini_rows = len(df_input)

        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)
        arr_input_idx = df_input.index

        # composite and get column idx for each pixel
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, info.nodata, info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
        res_comp_val_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))

    return res_comp_val_tup_list


def get_granule_paths(base_indir, year, utm_tile):
    l30_subpath = HlsDirUtil.build_path(Sensor.L30.name, year, utm_tile)
    l30_indir = f"{base_indir}/{l30_subpath}"
    l30_granule_dirs = file_util.list_dirs(l30_indir, suffix="v2.0", recursive=False)
    if len(l30_granule_dirs) == 0:
        logger.warning("no l30_granule_dirs found in l30_indir [%s], skip." % l30_indir)

    s30_subpath = HlsDirUtil.build_path(Sensor.S30.name, year, utm_tile)
    s30_indir = f"{base_indir}/{s30_subpath}"
    s30_granule_dirs = file_util.list_dirs(s30_indir, suffix="v2.0", recursive=False)
    if len(s30_granule_dirs) == 0:
        logger.warning("no s30_granule_dirs found in s30_indir [%s], skip." % s30_indir)

    return l30_granule_dirs, s30_granule_dirs


def do_parallel(sat, year, csv_file, base_indir, base_outdir, deg_tile, band_list, indir_shps, resolution,
                nodata=None, with_overwrite=False, batch_size_in_height=None, batch_size_in_width=None):
    tile_dict = _mpi_a_deg_tiling_comp_vi_impl.gen_tile_dict(csv_file)
    deg_tile = deg_tile.upper()
    utm_tiles = tile_dict[deg_tile]
    deg_tile_shp = "%s/%s.shp" % (indir_shps, deg_tile)

    if sat == Satellite.HLS:
        base_prefix = f"{sat.name}.{const.HLS_D30}"
    else:
        base_prefix = ""

    doys = set()
    doy_utm_sensor_path_dict = {}
    for utm in utm_tiles:
        l30_paths, s30_paths = get_granule_paths(base_indir, year, utm)

        for path in l30_paths:
            # Extract characters after YYYY -> DOY (positions 13-15)
            dirname = file_util.get_filename_in_path(path)
            doy = dirname.split(".")[3][4:7]  # "2024350" -> "350"
            doys.add(doy)
            doy_utm_sensor_path_dict.setdefault(f"{doy}.{utm}.{const.Sensor.L30}", []).append(path)

        for path in s30_paths:
            # Extract characters after YYYY -> DOY (positions 13-15)
            dirname = file_util.get_filename_in_path(path)
            doy = dirname.split(".")[3][4:7]  # "2024350" -> "350"
            doys.add(doy)
            doy_utm_sensor_path_dict.setdefault(f"{doy}.{utm}.{const.Sensor.S30}", []).append(path)

    if nodata is None:
        nodata = [const.HLS_NO_DATA]
    comp_freq = CompositeFrequency.CF_1_Day  # Daily
    composite = MedianComposite(comp_freq, invalid_data=nodata)

    doys = sorted(doys)
    n = len(doys)
    for i, doy in enumerate(doys):
        for band_str in band_list:
            logger.info(f"{i+1}/{n}, doy: {doy}, band: {band_str}")
            band_files = []
            for utm in utm_tiles:
                key = f"{doy}.{utm}.{const.Sensor.L30}"
                if key in doy_utm_sensor_path_dict and band_str in const.HLS_L30_BAND_DICT:
                    l30_bandname = const.HLS_L30_BAND_DICT[band_str]
                    for granule_path in doy_utm_sensor_path_dict[key]:
                        granule_name = file_util.get_filename_in_path(granule_path)
                        band_file = f"{granule_path}/{granule_name}.{l30_bandname}.tif"
                        if file_util.exists(band_file):
                            band_files.append(band_file)

                key = f"{doy}.{utm}.{const.Sensor.S30}"
                if key in doy_utm_sensor_path_dict and band_str in const.HLS_S30_BAND_DICT:
                    s30_bandname = const.HLS_S30_BAND_DICT[band_str]
                    for granule_path in doy_utm_sensor_path_dict[key]:
                        granule_name = file_util.get_filename_in_path(granule_path)
                        band_file = f"{granule_path}/{granule_name}.{s30_bandname}.tif"
                        if file_util.exists(band_file):
                            band_files.append(band_file)

            if not band_files:
                logger.warning(f"no band files found for doy ({doy}), band ({band_str}), skip...")
                continue

            # HLS.D30.N40W100.2024.026.Swir1.tif
            outfile = f"{base_outdir}/{deg_tile}/{base_prefix}.{deg_tile}.{year}.{doy}.{band_str}.tif"
            if not with_overwrite and file_util.exists(outfile):
                logger.warning(f"outfile exist: {outfile}, skip...")
                continue
            do_tiling_with_meta_output(sat, band_files, deg_tile_shp, outfile, resolution,
                                       batch_size_in_height, batch_size_in_width, composite, with_overwrite)


if __name__ == '__main__':
    """
    deg tiling from UTM composite directly, 
        the UTM will be reprojected with extent restriction by the degree shapefile, so we don't need to clip the utm
        composite as we did in previous workflow
    """
    try:
        logger.info("deg_tiling_comp_med_impl_direct starting...")
        begin_time = datetime.now()
        main()

        logger.info("deg_tiling_comp_med_impl_direct all done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        exit(-1)
