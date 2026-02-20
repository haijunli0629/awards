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
from awards.common.img import CompImg, LinearGapFillImgYearsQaSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.postprocess.core.serial import _linear_gap_fill_years_qa
from awards.postprocess.hls.linear_gap_fill_years_qa_mem import _build_comp_img
from awards.util import args_util, comp_util, file_util
from awards.util.rs_file_util import CompImgUtil

logger = logging.getLogger(__name__)


def process_single_band(sat: Satellite, indir, deg_tile, band_name, composite: Composite, outdir,
                        start_comp_intv: CompositeInterval, end_comp_intv: CompositeInterval,
                        batch_size_in_height, batch_size_in_width, with_overwrite=False,
                        with_indiv_meta=False):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)

    # ------------------------------- within a single year/across multiple years -----------------------------------
    for tgt_comp_intv in comp_intervals:
        year = tgt_comp_intv.year
        nth = tgt_comp_intv.nth
        indir_cur_year = f"{indir}/{year}/{deg_tile}/{comp_freq.name}"
        outdir_cur_year = f"{outdir}/{year}/{deg_tile}/{comp_freq.name}"
        # the file to be gap-filled
        suffix = f"{comp_freq.name}.{year}.{nth:02d}.{band_name}.tif"
        bandfiles = file_util.list_files(indir_cur_year, suffix, recursive=False)
        if len(bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir_cur_year, nth, comp_cnt, band_name))
            continue
        basename = f"{sat.name}.{const.HLS_C30}.{deg_tile}"
        outfile, out_meta_idx, out_meta_doy, out_meta_granule, out_meta_qa = CompImgUtil._gen_related_filepaths(
            outdir_cur_year, basename, suffix, with_indiv_meta, with_qa=True)
        if not with_overwrite and file_util.exists(outfile) and file_util.exists(out_meta_idx) \
                and file_util.exists(out_meta_doy) and file_util.exists(out_meta_qa):
            logger.warning(f"all outputs exist, skip. outfile: {outfile}")
            continue

        # -------------- 1. build image space, read all required val/doy/idx images at once into memory
        logger.info(f"find candidates files and build ImgSpace for current interval: {tgt_comp_intv}")
        in_comp_imgs: List[CompImg] = []
        candidate_comp_intvs, _, _ = comp_util.get_candi_comp_intv_for_gap_fill(tgt_comp_intv)
        for intv in candidate_comp_intvs:
            valid, comp_img = _build_comp_img(indir, deg_tile, band_name, composite, basename, intv, with_indiv_meta)
            if valid:
                in_comp_imgs.append(comp_img)

        if len(in_comp_imgs) == 0:
            raise ValueError(f"no candidate files found for all intervals for band ({band_name}) in dir ({indir})")

        img_space = LinearGapFillImgYearsQaSpace(sat, composite, in_comp_imgs, comp_intervals)

        if (img_space.min_candi_comp_intv == tgt_comp_intv or img_space.max_candi_comp_intv == tgt_comp_intv):
            logger.warning(f"tgt_comp_intv: ({tgt_comp_intv}), can not apply linear interpolation to the fist/last "
                           f"composite within the candidate_comp_intvs ({candidate_comp_intvs}), skipping")
            continue

        # -------------- 2. read data in root rank, send to other ranks
        info = img_space.info
        if batch_size_in_height is None:
            batch_size_in_height = info.height
        if batch_size_in_width is None:
            batch_size_in_width = info.width

        _linear_gap_fill_years_qa.do(img_space, tgt_comp_intv, outfile, batch_size_in_height, batch_size_in_width,
                                     out_meta_idx, out_meta_doy, out_meta_qa, with_overwrite)


def do(indir, deg_tile, band_list, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite=False, with_individual_meta=False):
    comp_freq = FREQUENCY_DICT[frequency]
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % frequency, const.COMPOSITE_FREQUENCY_USAGE)

    composite = Composite(comp_freq, invalid_data=[nodata])

    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_comp_intv = CompositeInterval(start_year, start_nth, comp_freq)
    end_comp_intv = CompositeInterval(end_year, end_nth, comp_freq)

    for band in band_list:
        logger.info(f"linear_gap_fill_years_qa, band: {band}")
        process_single_band(Satellite.HLS, indir, deg_tile, band, composite, outdir, start_comp_intv, end_comp_intv,
                            batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


def add_args_parser():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation, across multiple years")
    parser.add_argument('-i',
                        '--indir',
                        help='base input dir without the year number as subdir, e.g., C30.med.geo.deg',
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
    args_util.add_arg_for_individual_meta(parser)
    args_util.add_arg_for_band_str_list(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    deg_tile = args.deg_tile
    band_str_list = args.band_str_list
    nodata = args.nodata
    start_year_nth = args.start_year_nth
    end_year_nth = args.end_year_nth
    frequency = args.frequency
    outdir = args.outdir
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_individual_meta = args.with_individual_meta

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = const.HLS_NO_DATA

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    logger.info(f"start_year_nth: {start_year_nth}, end_year_nth: {end_year_nth}, bands: {band_str_list}")

    do(indir, deg_tile, band_str_list, nodata, frequency, outdir, start_year_nth, end_year_nth,
       batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


if __name__ == '__main__':
    """ gap fill by linear interpolation across years"""
    try:
        begin_time = datetime.now()
        logger.info("linear_gap_fill_years_qa starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("linear_gap_fill_years_qa done, running_time: %s" % running_time)
        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)
