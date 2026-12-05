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

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.metrics.core import metrics
from awards.util import args_util, comp_util, file_util, mpi_util, rf_util

logger = logging.getLogger(__name__)


def get_vi_info_dict(vi_img_space: ImgSpace,
                     batch_size_in_height=None, batch_size_in_width=None,
                     invalid_data: List = None, with_invalid=False):
    logger.info("metrics_in_batch_vi_info...")
    # ==================== read basic info, prepare for mpi running
    info = vi_img_space.info
    width = info.width
    height = info.height
    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    rank_size = 1
    rank = 0
    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    logger.info("read vi img_space...")
    i = 0
    cnt = len(batch_idx_in_rank)
    dict_idx_vi_tup = {}
    dict_val_tup_list_vi_stat = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("metrics_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        df_vi = vi_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_vi)

        # we don't remove rows with all Nan where, otherwise, the reshape from 3d array to 2d array will cause errors
        #  due to inconsistent size
        # df_vi = _mpi_band.validate_df_input(df_vi, invalid_data)  # remove rows with all Nan
        arr_input_idx = df_vi.index  # initial index

        arr_sorted_vi_idx, df_all_idx, df_vi_stat = \
            metrics.get_band_vi_rank_idx(df_vi, invalid_data, ysize, xsize)
        dict_idx_vi_tup[idx.idx] = (df_vi, arr_sorted_vi_idx, df_all_idx, df_vi_stat)

        # bands corresponding to ranked VI
        for col in df_vi_stat:
            tmp_comp_val = df_vi_stat[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=np.int16)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list_vi_stat.keys():
                tmp_tup_list = dict_val_tup_list_vi_stat[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list_vi_stat = {**dict_val_tup_list_vi_stat, col: tmp_tup_list}

    return dict_idx_vi_tup, dict_val_tup_list_vi_stat


def metrics_in_batch(img_space: ImgSpace, dict_vi_info: dict, batch_idx_in_rank, batch_size_in_height,
                     batch_size_in_width, vi="NDVI"):
    info = img_space.info
    width = info.width
    height = info.height
    nodata = [info.nodata]

    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"metrics_in_batch, {batch_idx_in_rank}")
    dict_val_tup_list_band = {}
    dict_val_tup_list_vi_rank = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("metrics_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        logger.info("read band img_space...")
        df_band = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ini_rows = len(df_band)

        # we don't remove rows with all Nan where, otherwise, the reshape from 3d array to 2d array will cause errors
        #  due to inconsistent size
        # df_band = _mpi_band.validate_df_input(df_band, invalid_data)  # remove rows with all Nan
        arr_input_idx = df_band.index  # initial index

        logger.info(f"get vi info tuple from dict for idx {idx.idx}...")
        df_vi, arr_sorted_vi_idx, df_all_idx, df_vi_stat = dict_vi_info.get(idx.idx)
        if len(df_vi) != len(arr_input_idx):
            raise ValueError(f"the length of df_vi ({len(df_vi)}) != the length of df_band ({len(df_band)}), "
                             f"after _mpi_band.validate_df_input")

        tmp_df_stat_band, tmp_df_stat_vi_rank = metrics.calc_all(
            df_band, nodata, ysize, xsize, arr_sorted_vi_idx, df_all_idx, vi)

        # TMP CODE
        # outdir = r"Z:\data\HLS.out\test.stat.C30.med.deg.fill.met.tmp.N40W100.nodata.fix.batch\2021.01-2021.52\N40W100\CF_1_Week"
        # file_util.mkdir(outdir)
        # df_band.head(1000).to_csv(f"{outdir}/df_band.csv", index=False, header=True, sep=',')
        # df_vi.head(1000).to_csv(f"{outdir}/df_vi.csv", index=False, header=True, sep=',')
        # df_all_idx.head(1000).to_csv(f"{outdir}/df_all_idx.csv", index=False, header=True, sep=',')

        for col in tmp_df_stat_band:
            tmp_comp_val = tmp_df_stat_band[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=info.dtype)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list_band.keys():
                tmp_tup_list = dict_val_tup_list_band[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list_band = {**dict_val_tup_list_band, col: tmp_tup_list}

        # bands corresponding to ranked VI
        for col in tmp_df_stat_vi_rank:
            tmp_comp_val = tmp_df_stat_vi_rank[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=np.int16)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list_vi_rank.keys():
                tmp_tup_list = dict_val_tup_list_vi_rank[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list_vi_rank = {**dict_val_tup_list_vi_rank, col: tmp_tup_list}

    return dict_val_tup_list_band, dict_val_tup_list_vi_rank


def _core_do(img_space: ImgSpace, dict_vi_info: dict, outdir, out_basename=None,
             batch_size_in_height=None, batch_size_in_width=None,
             with_overwrite=False, vi="NDVI", with_vi_rank=True, invalid_data=None):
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
    dict_val_tup_list_band, dict_val_tup_list_vi_rank = \
        metrics.calc_metrics_all_in_batch(img_space, dict_vi_info, batch_idx_in_rank, batch_size_in_height,
                                          batch_size_in_width, vi=vi, with_vi_rank=with_vi_rank,
                                          invalid_data=invalid_data)

    logger.info("write stats images for band...")
    for key, val in dict_val_tup_list_band.items():
        stat_col = key
        val_tup_list = val
        outfile = f"{outdir}/{out_basename}.{stat_col}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exits and skip: {outfile}")
        else:
            mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype,
                                           nodata=const.Int16_NoData)

    if with_vi_rank:
        logger.info("write stats images for band corresponding to ranked VI...")
        for key, val in dict_val_tup_list_vi_rank.items():
            stat_col = key
            val_tup_list = val
            outfile = f"{outdir}/{out_basename}.{stat_col}.tif"
            if not with_overwrite and file_util.exists(outfile):
                logger.warning(f"outfile exits and skip: {outfile}")
            else:
                mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width,
                                               geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype,
                                               nodata=const.Int16_NoData)


def process_vi(sat: Satellite, indir, deg_tile, vi_band, composite: Composite, outdir,
               start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
               batch_size_in_height, batch_size_in_width, vi="NDVI", with_overwrite=False):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)
    basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}.{comp_freq.name}." \
               f"{start_comp_intv.to_string()}-{end_comp_intv.to_string()}.{vi}"
    # ------------------------------- within a single year/across multiple years -----------------------------------
    years = set()
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        years.add(year)

    dict_year_tifs = {}
    for year in years:
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        tifs = file_util.list_files(indir_cur_year, f"{vi_band}.tif", recursive=False)
        dict_year_tifs[year] = tifs
        logger.debug(f"get vi tifs for year: {year}, cnt: {len(tifs)}")

    bandfiles_vi = []
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        # # get VI files for ranking
        suffix = f"{comp_freq.name}.{year}.{nth:02d}.{vi_band}.tif"
        year_tifs = dict_year_tifs[year]
        cur_bandfiles_vi = file_util.select_files(year_tifs, suffix)
        if len(cur_bandfiles_vi) == 0:
            logger.warning("no vi band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, vi_band))
            continue
        bandfiles_vi.append(cur_bandfiles_vi)

    all_bandfiles_vi = list(itertools.chain.from_iterable(bandfiles_vi))
    vi_img_space = ImgSpace(sat, all_bandfiles_vi)

    invalid_data = list(composite.invalid_data) if composite.invalid_data else [int(vi_img_space.info.nodata)]
    dict_vi_info, dict_val_tup_list_vi_stat = get_vi_info_dict(vi_img_space, batch_size_in_height, batch_size_in_width,
                                                               invalid_data=invalid_data)
    info = vi_img_space.info
    logger.info(f"write VI ({vi}) stats images ...")
    tile_outdir = f"{outdir}/{start_comp_intv.to_string()}-{end_comp_intv.to_string()}/{deg_tile}/{comp_freq.name}"
    for key, val in dict_val_tup_list_vi_stat.items():
        stat_col = key
        val_tup_list = val
        outfile = f"{tile_outdir}/{basename}.{stat_col}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exits and skip: {outfile}")
        else:
            mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=info.gdal_dtype,
                                           nodata=const.Int16_NoData)

    return dict_vi_info


def process_single_band(sat: Satellite, indir, deg_tile, band_name, vi_band, composite: Composite, outdir,
                        start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
                        batch_size_in_height, batch_size_in_width, dict_vi_info, with_overwrite=False):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)

    # HLS.C30.N40W110.2021.40-2022.39.Blue.smax.tif
    # HLS.C30.N40W110.2021.40-2022.39.Blue.smax.ndvi.tif  # if ranking by ndvi
    basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}.{comp_freq.name}." \
               f"{start_comp_intv.to_string()}-{end_comp_intv.to_string()}.{band_name}"
    # ------------------------------- within a single year/across multiple years -----------------------------------
    bandfiles = []
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        # the file to be gap-filled
        suffix = f"{comp_freq.name}.{year}.{nth:02d}.{band_name}.tif"
        cur_bandfiles = file_util.list_files(indir_cur_year, suffix, recursive=False)
        if len(cur_bandfiles) == 0:
            logger.warning(f"no band files matched by {composite} indir ({indir_cur_year}) with suffix ({suffix}), "
                           f"{nth}/{comp_cnt}, band: {band_name}, skip.")
            continue
        bandfiles.append(cur_bandfiles)

    all_bandfiles = list(itertools.chain.from_iterable(bandfiles))
    img_space = ImgSpace(sat, all_bandfiles)
    tile_outdir = f"{outdir}/{start_comp_intv.to_string()}-{end_comp_intv.to_string()}/{deg_tile}/{comp_freq.name}"
    if band_name != vi_band:
        with_vi_rank = True
    else:
        with_vi_rank = False
    invalid_data = list(composite.invalid_data) if composite.invalid_data else [int(img_space.info.nodata)]
    _core_do(img_space, dict_vi_info, tile_outdir, basename, batch_size_in_height, batch_size_in_width,
             with_overwrite, vi_band, with_vi_rank, invalid_data=invalid_data)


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

    all_flag_suffix = f".{start_year_nth}-{end_year_nth}.all{const.SUFFIX_MET_SUCCESS}"
    flag_dir = f"{outdir}/{start_year_nth}-{end_year_nth}.flag/{deg_tile}/{comp_freq.name}"
    if not with_overwrite:
        flags = file_util.list_files(flag_dir, all_flag_suffix, recursive=False)
        if len(flags) > 0:
            flag = flags[-1]
            logger.warning("already processed, outdir: %s, latest flag: %s, skip." % (outdir, flag))
            return

    # get vi infor at once
    logger.info("metrics_all, process_vi...")
    dict_vi_info = process_vi(Satellite.HLS, indir, deg_tile, vi_band, composite, outdir, start_comp_intv,
                              end_comp_intv, batch_size_in_height, batch_size_in_width, vi_band, with_overwrite)

    # dict_vi_info = None

    for band in band_list:
        logger.info(f"metrics_bands, process_single_band: {band}")
        flag_suffix = f".{start_year_nth}-{end_year_nth}.{band}{const.SUFFIX_MET_SUCCESS}"

        # ----------- tmp code
        # if band in const.HLS_SR_BAND_STR_LIST:
        #     logger.warning(f"temp code, skip SR band, which should have already been done...")
        #     flag = file_util.touch_newest_flag(flag_dir, flag_suffix)
        #     logger.info(f"metrics_bands, process_single_band: {band}, done, flag: {flag}")
        #     continue
        # ----------- tmp code ends

        if not with_overwrite:
            flags = file_util.list_files(flag_dir, flag_suffix, recursive=False)
            if len(flags) > 0:
                flag = file_util.get_filename_in_path(flags[-1])
                logger.warning("already processed, outdir: %s, latest flag: %s, skip." % (outdir, flag))
                continue

        process_single_band(Satellite.HLS, indir, deg_tile, band, vi_band, composite, outdir, start_comp_intv,
                            end_comp_intv, batch_size_in_height, batch_size_in_width, dict_vi_info, with_overwrite)

        flag = file_util.touch_newest_flag(flag_dir, flag_suffix)
        logger.info(f"metrics_bands, process_single_band: {band}, done, flag: {flag}")

    flag = file_util.touch_newest_flag(flag_dir, all_flag_suffix)
    logger.info(f"metrics_all, all done, flag: {flag}")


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

    logger.info(
        f"start_year_nth: {start_year_nth}, end_year_nth: {end_year_nth}, bands: {band_str_list}, vi: {vi_band}")

    do(indir, deg_tile, band_str_list, vi_band, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    """
    1. calculate metrics of a band given specific starting and ending composite intervals (across years) 
    2. calculate metrics of a band given specific starting and ending composite intervals (across years), 
    based on VI ranking """
    try:
        begin_time = datetime.now()
        logger.info("metrics_all starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("metrics_all done, running_time: %s" % running_time)
        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)
