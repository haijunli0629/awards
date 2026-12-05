#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import itertools
import logging
import math

from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import ImgSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.metrics.core import metrics
from awards.util import comp_util, file_util, mpi_util

logger = logging.getLogger(__name__)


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
    dict_val_tup_list_band, dict_val_tup_list_vi_rank = metrics.calc_metrics_all_in_batch(
        img_space, dict_vi_info, batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
        vi=vi, with_vi_rank=with_vi_rank, invalid_data=invalid_data)

    logger.info("write stats images for band...")
    for key, val in dict_val_tup_list_band.items():
        stat_col = key
        val_tup_list = val
        outfile = f"{outdir}/{out_basename}.{stat_col}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exits and skip: {outfile}")
        else:
            mpi_util.write_tup_list_to_tif(val_tup_list, outfile, height=info.height, width=info.width,
                                           geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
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
                                               geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                               nodata=const.Int16_NoData)


def _resolve_s2_indir(indir, deg_tile, year, comp_freq, frequency_key, resolution="10m"):
    # Check year-subdivided layout first ({indir}/{tile}/{freq}.{res}/{year}) before flat ({indir}/{tile}/{freq}.{res})
    year_sub_candidate = f"{indir}/{deg_tile}/{frequency_key}.{resolution}/{year}"
    if file_util.exists(year_sub_candidate):
        return year_sub_candidate
    candidate = f"{indir}/{deg_tile}/{frequency_key}.{resolution}"
    if file_util.exists(candidate):
        return candidate
    year_candidate = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
    if file_util.exists(year_candidate):
        return year_candidate
    return candidate


def process_vi(sat: Satellite, indir, deg_tile, vi_band, composite: Composite, outdir,
               start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
               batch_size_in_height, batch_size_in_width, vi="NDVI", with_overwrite=False,
               frequency_key="10d", resolution="10m"):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)
    basename = f"{sat.name}.{deg_tile}.{comp_freq.name}." \
               f"{start_comp_intv.to_string()}-{end_comp_intv.to_string()}.{vi}"
    # ------------------------------- within a single year/across multiple years -----------------------------------
    bandfiles_vi = []
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = _resolve_s2_indir(indir, deg_tile, year, comp_freq, frequency_key, resolution)
        # get VI files for ranking
        suffix = f"{year}.{nth:02d}.{vi_band}.tif"
        cur_bandfiles_vi = file_util.list_files(indir_cur_year, suffix, recursive=False)
        if len(cur_bandfiles_vi) == 0:
            logger.warning("no vi band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, vi_band))
            continue
        bandfiles_vi.append(cur_bandfiles_vi)

    all_bandfiles_vi = list(itertools.chain.from_iterable(bandfiles_vi))
    if len(all_bandfiles_vi) == 0:
        raise ValueError(f"no VI ({vi_band}) files found in {indir} for tile {deg_tile} "
                         f"({start_comp_intv.to_string()}-{end_comp_intv.to_string()})")
    vi_img_space = ImgSpace(sat, all_bandfiles_vi)
    # Prefer the VI raster's own NoData (-32768) so band nodata overrides (e.g. 0 on S2 SR) never corrupt signed VI
    if vi_img_space.info.nodata is not None:
        invalid_data = [int(vi_img_space.info.nodata)]
    elif composite.invalid_data:
        invalid_data = list(composite.invalid_data)
    else:
        invalid_data = [const.Int16_NoData]
    dict_vi_info, dict_val_tup_list_vi_stat = metrics.calc_vi_info_dict(
        vi_img_space, batch_size_in_height, batch_size_in_width, invalid_data=invalid_data)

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
                                           geos=info.geos, proj=info.proj, gdal_dtype=gdal.GDT_Int16,
                                           nodata=const.Int16_NoData)

    return dict_vi_info


def process_single_band(sat: Satellite, indir, deg_tile, band_name, vi_band, composite: Composite, outdir,
                        start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
                        batch_size_in_height, batch_size_in_width, dict_vi_info, with_overwrite=False,
                        frequency_key="10d", resolution="10m"):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)

    # S2.C30.N40W110.2021.40-2022.39.Blue.smax.tif
    # S2.C30.N40W110.2021.40-2022.39.Blue.smax.ndvi.tif  # if ranking by ndvi
    basename = f"{sat.name}.{deg_tile}.{comp_freq.name}." \
               f"{start_comp_intv.to_string()}-{end_comp_intv.to_string()}.{band_name}"
    # ------------------------------- within a single year/across multiple years -----------------------------------
    bandfiles = []
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = _resolve_s2_indir(indir, deg_tile, year, comp_freq, frequency_key, resolution)
        # the file to be gap-filled
        suffix = f"{year}.{nth:02d}.{band_name}.tif"
        cur_bandfiles = file_util.list_files(indir_cur_year, suffix, recursive=False)
        if len(cur_bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, band_name))
            continue
        bandfiles.append(cur_bandfiles)

    all_bandfiles = list(itertools.chain.from_iterable(bandfiles))
    if len(all_bandfiles) == 0:
        logger.warning(f"no band files found for band {band_name} in {indir} ({deg_tile}), skip.")
        return
    img_space = ImgSpace(sat, all_bandfiles)
    tile_outdir = f"{outdir}/{start_comp_intv.to_string()}-{end_comp_intv.to_string()}/{deg_tile}/{comp_freq.name}"
    if band_name == vi_band:
        with_vi_rank = False
    else:
        with_vi_rank = True
    # Prefer the raster's own NoData metadata (e.g. 0 on S2 SR, -32768 on NBAR/VI)
    if img_space.info.nodata is not None:
        invalid_data = [int(img_space.info.nodata)]
    elif composite.invalid_data:
        invalid_data = list(composite.invalid_data)
    else:
        invalid_data = [const.Int16_NoData]
    _core_do(img_space, dict_vi_info, tile_outdir, basename, batch_size_in_height, batch_size_in_width,
             with_overwrite, vi_band, with_vi_rank, invalid_data=invalid_data)


def do(indir, deg_tile, band_list, vi_band, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite=False, resolution="10m"):
    comp_freq = FREQUENCY_DICT.get(frequency)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (frequency, const.COMPOSITE_FREQUENCY_USAGE))

    if isinstance(nodata, (list, tuple)):
        invalid_data = [int(v) for v in nodata]
    elif nodata is not None:
        invalid_data = [int(nodata)]
    else:
        invalid_data = [const.Int16_NoData]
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
    dict_vi_info = process_vi(Satellite.S2, indir, deg_tile, vi_band, composite, outdir, start_comp_intv,
                              end_comp_intv, batch_size_in_height, batch_size_in_width, vi_band, with_overwrite,
                              frequency_key=frequency, resolution=resolution)

    for band in band_list:
        logger.info(f"metrics_bands, process_single_band: {band}")
        flag_suffix = f".{start_year_nth}-{end_year_nth}.{band}{const.SUFFIX_MET_SUCCESS}"
        if not with_overwrite:
            flags = file_util.list_files(flag_dir, flag_suffix, recursive=False)
            if len(flags) > 0:
                flag = file_util.get_filename_in_path(flags[-1])
                logger.warning("already processed, outdir: %s, latest flag: %s, skip." % (outdir, flag))
                continue

        process_single_band(Satellite.S2, indir, deg_tile, band, vi_band, composite, outdir, start_comp_intv,
                            end_comp_intv, batch_size_in_height, batch_size_in_width, dict_vi_info, with_overwrite,
                            frequency_key=frequency, resolution=resolution)

        flag = file_util.touch_newest_flag(flag_dir, flag_suffix)
        logger.info(f"metrics_bands, process_single_band: {band}, done, flag: {flag}")

    flag = file_util.touch_newest_flag(flag_dir, all_flag_suffix)
    logger.info(f"metrics_all, all done, flag: {flag}")

