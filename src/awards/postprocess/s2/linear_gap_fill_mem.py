#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import argparse
import logging
import sys
from datetime import datetime
from typing import List

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import CompImg, LinearGapFillImgYearsSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.postprocess.core.serial import _linear_gap_fill_years_mem
from awards.util import args_util, comp_util, file_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)


def _build_comp_img(indir, band_name, composite: Composite, basename, comp_intv: CompositeInterval,
                    with_indiv_meta=False, ck_exist=True, resolution=const.R10M):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    can_year = comp_intv.year
    can_nth = comp_intv.nth
    suffix = f"{comp_freq.name}.{resolution}.{can_year}.{can_nth:02d}.{band_name}.tif"
    band_file, idx_file, doy_file, granule_file = CompImgUtil._gen_related_filepaths(
        indir, basename, suffix, with_indiv_meta)
    valid = False
    if ck_exist:
        a = file_util.exists(band_file)
        b = file_util.exists(idx_file)
        c = file_util.exists(doy_file)
        valid = file_util.exists(band_file) and file_util.exists(idx_file) and file_util.exists(doy_file)
        if not valid:
            logger.warning("%s/%s: one of current candidate files does not exists, skip. band_file: %s, "
                           "idx_file: %s, doy_file: %s" % (can_nth, comp_cnt, band_file, idx_file, doy_file))

    comp_img = CompImg(comp_intv, band_file=band_file, doy_file=doy_file, idx_file=idx_file, granule_file=granule_file)
    return valid, comp_img


def process_single_band(sat: Satellite, indir, deg_tile, band_name, composite: Composite, outdir,
                        start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
                        batch_size_in_height, batch_size_in_width, with_overwrite=False, with_indiv_meta=False):
    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)
    _, cand_prev, _ = comp_util.get_candi_comp_intv_for_gap_fill(start_comp_intv)
    _, _, cand_nxt = comp_util.get_candi_comp_intv_for_gap_fill(end_comp_intv)
    # the full range of intvs including pre/nxt for boundary intv (missing boundary files are skipped gracefully)
    all_comp_intervals = cand_prev + comp_intervals + cand_nxt

    # ------------------------------- within a single year/across multiple years -----------------------------------
    basename = f"{sat.name}.{deg_tile}"
    in_comp_imgs: List[CompImg] = []
    for intv in all_comp_intervals:
        valid, comp_img = _build_comp_img(indir, band_name, composite, basename, intv, with_indiv_meta)
        if valid:
            in_comp_imgs.append(comp_img)

    if len(in_comp_imgs) == 0:
        raise ValueError(f"no candidate files found for all intervals for band ({band_name}) in dir ({indir})")

    present_intvs = {c.comp_intv for c in in_comp_imgs}
    tgt_comp_intvs = [intv for intv in comp_intervals if intv in present_intvs]
    if len(tgt_comp_intvs) == 0:
        logger.warning(f"no target intervals present on disk for band ({band_name}) in dir ({indir}), skip.")
        return

    img_space = LinearGapFillImgYearsSpace(sat, composite, in_comp_imgs, tgt_comp_intvs)

    # -------------- 2. read data in root rank, send to other ranks
    info = img_space.info
    if batch_size_in_height is None:
        batch_size_in_height = info.height
    if batch_size_in_width is None:
        batch_size_in_width = info.width

    out_comp_imgs: List[CompImg] = []
    for intv in tgt_comp_intvs:
        _, comp_img = _build_comp_img(outdir, band_name, composite, basename, intv, with_indiv_meta, ck_exist=False)
        out_comp_imgs.append(comp_img)

    _linear_gap_fill_years_mem.do(img_space, out_comp_imgs, batch_size_in_height, batch_size_in_width, with_overwrite)


def do(indir, deg_tile, band_list, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width,
       with_overwrite=False, with_individual_meta=False):
    comp_freq = FREQUENCY_DICT.get(frequency)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (frequency, const.COMPOSITE_FREQUENCY_USAGE))

    if isinstance(nodata, (list, tuple)):
        invalid_data = [int(v) for v in nodata]
    elif nodata is not None:
        invalid_data = [int(nodata)]
    else:
        invalid_data = [const.Zero]
    if const.Int16_NoData not in invalid_data:
        invalid_data.append(const.Int16_NoData)
    composite = Composite(comp_freq, invalid_data=invalid_data)

    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_comp_intv = CompositeInterval(start_year, start_nth, comp_freq)
    end_comp_intv = CompositeInterval(end_year, end_nth, comp_freq)

    all_flag_suffix = f".{start_year_nth}-{end_year_nth}.all{const.SUFFIX_FILL_SUCCESS}"
    flag_dir = outdir
    if not with_overwrite:
        flags = file_util.list_files(flag_dir, all_flag_suffix, recursive=False)
        if len(flags) > 0:
            flag = flags[-1]
            logger.warning("already processed, outdir: %s, latest flag: %s, skip." % (outdir, flag))
            return

    for band in band_list:
        logger.info(f"linear_gap_fill_mem, band: {band}")

        flag_suffix = f".{start_year_nth}-{end_year_nth}.{band}{const.SUFFIX_FILL_SUCCESS}"
        if not with_overwrite:
            flags = file_util.list_files(flag_dir, flag_suffix, recursive=False)
            if len(flags) > 0:
                flag = file_util.get_filename_in_path(flags[-1])
                logger.warning("already processed, outdir: %s, latest flag: %s, skip." % (outdir, flag))
                continue

        process_single_band(Satellite.S2, indir, deg_tile, band, composite, outdir, start_comp_intv, end_comp_intv,
                            batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)

        flag = file_util.touch_newest_flag(flag_dir, flag_suffix)
        logger.info(f"linear_gap_fill_years_qa_mem, band: {band}, done, flag: {flag}")

    flag = file_util.touch_newest_flag(flag_dir, all_flag_suffix)
    logger.info(f"linear_gap_fill_years_qa, all done, flag: {flag}")


def add_args_parser():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation in MPI")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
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
                        help="output directory")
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
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)
    args_util.add_arg_for_individual_meta(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    deg_tile = args.deg_tile
    band_list = args.band_list
    nodata = args.nodata
    start_year_nth = args.start_year_nth
    end_year_nth = args.end_year_nth
    frequency = args.frequency
    outdir = args.outdir
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    with_individual_meta = args.with_individual_meta

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = [const.Zero]
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)

    logger.info(f"start_year_nth: {start_year_nth}, end_year_nth: {end_year_nth}, bands: {band_list}")

    do(indir, deg_tile, band_list, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


if __name__ == '__main__':
    """ gap fill by linear interpolation """
    try:
        begin_time = datetime.now()
        logger.info("linear_gap_fill_mem starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("linear_gap_fill_mem done, running_time: %s" % running_time)

    except Exception as e:
        logger.exception(e)
        exit(-1)
