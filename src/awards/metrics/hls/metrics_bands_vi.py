#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import argparse
import itertools
import logging
import math
import sys
from datetime import datetime
from typing import List

import numpy as np
from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.metrics.core import metrics
from awards.util import args_util, comp_util, file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)


def metrics_in_batch(img_space: ImgSpace, vi_img_space: ImgSpace, batch_idx_in_rank, batch_size_in_height,
                     batch_size_in_width, invalid_data: List = None, with_invalid=False, vi="ndvi"):
    info = img_space.info
    width = info.width
    height = info.height
    band_nodata = [int(info.nodata)] if info.nodata is not None else (
        list(invalid_data) if invalid_data else [const.HLS_NO_DATA])
    vi_nodata = [int(vi_img_space.info.nodata)] if vi_img_space.info.nodata is not None else [const.Int16_NoData]

    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"metrics_in_batch, {batch_idx_in_rank}")
    dict_val_tup_list = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("metrics_in_batch, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input (keep full aligned grid without dropping rows independently across band and VI)
        logger.info("read band img_space...")
        df_band = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_band)
        arr_input_idx = df_band.index  # initial index

        logger.info("read vi img_space...")
        df_vi = vi_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        if len(df_vi) != len(arr_input_idx):
            raise ValueError(f"the length of df_vi ({len(df_vi)}) != the length of df_band ({len(df_band)})")

        tmp_df_stat = metrics.calc_met_band_vi_rank(df_band, df_vi, band_nodata, vi, vi_invalid_data=vi_nodata)

        for col in tmp_df_stat:
            tmp_comp_val = tmp_df_stat[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=np.int16)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list.keys():
                tmp_tup_list = dict_val_tup_list[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list = {**dict_val_tup_list, col: tmp_tup_list}

    return dict_val_tup_list


def _core_do(img_space: ImgSpace, vi_img_space: ImgSpace, outdir, out_basename=None, batch_size_in_height=None,
             batch_size_in_width=None, invalid_data: List = None, with_overwrite=False, vi="ndvi"):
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

    rank_size = 1
    rank = 0
    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    dict_val_tup_list = metrics_in_batch(img_space, vi_img_space, batch_idx_in_rank, batch_size_in_height,
                                         batch_size_in_width, invalid_data, vi=vi)

    # write stats images
    for key, val in dict_val_tup_list.items():
        stat_col = key
        val_tup_list = val
        outfile = f"{outdir}/{out_basename}.{stat_col}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exits and skip: {outfile}")
        else:
            mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                           nodata=const.Int16_NoData)


def process_single_band(sat: Satellite, indir, deg_tile, band_name, vi_band, composite: Composite, outdir,
                        start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
                        batch_size_in_height, batch_size_in_width, with_overwrite=False):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)

    # HLS.C30.N40W110.2021.40-2022.39.Blue.smax.tif
    # HLS.C30.N40W110.2021.40-2022.39.Blue.smax.ndvi.tif  # if ranking by ndvi
    basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}.{comp_freq.name}." \
               f"{start_comp_intv.to_string()}-{end_comp_intv.to_string()}.{band_name}"
    # ------------------------------- within a single year/across multiple years -----------------------------------
    years = set()
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        years.add(year)

    dict_year_tifs = {}
    for year in years:
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        tifs = file_util.list_files(indir_cur_year, f"{band_name}.tif", recursive=False)
        dict_year_tifs[year] = tifs
        logger.debug(f"get band tifs for year: {year}, band: {band_name}, cnt: {len(tifs)}")

    bandfiles = []
    bandfiles_vi = []
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        # Only include intervals where BOTH band and VI files exist so columns stay date-aligned
        suffix = f"{comp_freq.name}.{year}.{nth:02d}.{band_name}.tif"
        year_tifs = dict_year_tifs[year]
        cur_bandfiles = file_util.select_files(year_tifs, suffix)
        if len(cur_bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, band_name))
            continue

        # get VI files for ranking
        suffix_vi = f"{comp_freq.name}.{year}.{nth:02d}.{vi_band}.tif"
        cur_bandfiles_vi = file_util.list_files(indir_cur_year, suffix_vi, recursive=False)
        if len(cur_bandfiles_vi) == 0:
            logger.warning("no vi band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, vi_band))
            continue
        bandfiles.append(cur_bandfiles)
        bandfiles_vi.append(cur_bandfiles_vi)

    all_bandfiles = list(itertools.chain.from_iterable(bandfiles))
    all_bandfiles_vi = list(itertools.chain.from_iterable(bandfiles_vi))
    if len(all_bandfiles) == 0 or len(all_bandfiles_vi) == 0:
        logger.warning(f"no paired band ({band_name}) / VI ({vi_band}) files found in {indir} ({deg_tile}), skip.")
        return
    img_space = ImgSpace(sat, all_bandfiles)
    vi_img_space = ImgSpace(sat, all_bandfiles_vi)
    tile_outdir = f"{outdir}/{deg_tile}/{comp_freq.name}"
    _core_do(img_space, vi_img_space, tile_outdir, basename, batch_size_in_height, batch_size_in_width,
             composite.invalid_data, with_overwrite, vi_band)


def do(indir, deg_tile, band_list, vi_band, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite=False):
    comp_freq = FREQUENCY_DICT.get(frequency)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (frequency, const.COMPOSITE_FREQUENCY_USAGE))

    if isinstance(nodata, (list, tuple)):
        invalid_data = [int(v) for v in nodata]
    elif nodata is not None:
        invalid_data = [int(nodata)]
    else:
        invalid_data = [const.HLS_NO_DATA]
    composite = Composite(comp_freq, invalid_data=invalid_data)

    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_comp_intv = CompositeInterval(start_year, start_nth, comp_freq)
    end_comp_intv = CompositeInterval(end_year, end_nth, comp_freq)

    for band in band_list:
        logger.info(f"metrics_bands, band: {band}")
        process_single_band(Satellite.HLS, indir, deg_tile, band, vi_band, composite, outdir, start_comp_intv,
                            end_comp_intv, batch_size_in_height, batch_size_in_width, with_overwrite)


def add_args_parser():
    parser = argparse.ArgumentParser(description="across multiple years")
    parser.add_argument('-i',
                        '--indir',
                        help='base input dir without the year number as subdir, e.g., C30.med.geo.deg',
                        required=True)
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument('-vi',
                        '--vi_band',
                        help='vi band used for ranking',
                        required=True)
    parser.add_argument('-nd',
                        '--nodata',
                        nargs='+',
                        type=int,
                        help='nodata',
                        required=False)
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-start_year_nth',
                        '--start_year_nth',
                        required=True,
                        help="the start year and nth of frequency to composite, e.g., 2021.27")
    parser.add_argument('-end_year_nth',
                        '--end_year_nth',
                        required=True,
                        help="the end year and nth of frequency to composite, e.g., 2022.27")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir without the year number as subdir, e.g., C30.med.geo.deg.fill")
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
    args_util.add_arg_for_band_str_list(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    deg_tile = args.deg_tile
    vi_band = args.vi_band
    band_str_list = args.band_str_list
    nodata = args.nodata
    start_year_nth = args.start_year_nth
    end_year_nth = args.end_year_nth
    frequency = args.frequency
    outdir = args.outdir
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = const.HLS_NO_DATA

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    logger.info(f"start_year_nth: {start_year_nth}, end_year_nth: {end_year_nth}, bands: {band_str_list}, vi: {vi_band}")

    do(indir, deg_tile, band_str_list, vi_band, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    """ calculate metrics of a band given specific starting and ending composite intervals (across years), 
    based on VI ranking """
    try:
        begin_time = datetime.now()
        logger.info("metrics_bands_vi starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("metrics_bands_vi done, running_time: %s" % running_time)
        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)
