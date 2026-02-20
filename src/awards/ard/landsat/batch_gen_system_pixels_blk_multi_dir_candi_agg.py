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
import sys
from datetime import datetime

from awards.ard.const import CROP_END_INTV, CROP_START_INTV
from awards.ard.landsat import gen_system_pixels_multi_dir_agg
from awards.common import const
from awards.util import data_util, file_util

logger = logging.getLogger(__name__)

CHUNK_SIZE = 100000


def do_parallel(blk_ids, indir_sr, indir_vi, indir_dem, indir_cand, outdir, tgt_indir, tgt_suffix,
                year, start_intv, end_intv, with_merge=True, out_nodata=const.Int16_NoData, with_overwrite=False,
                spacing_pix=10):
    cnt_blk = len(blk_ids)
    i = 0
    outdir_csv = "%s/csv" % outdir
    outdir_tif = "%s/tif" % outdir
    file_util.mkdir(outdir_csv)
    file_util.mkdir(outdir_tif)
    out_csv_final = f"{outdir_csv}/all.spacing.{spacing_pix}.csv"
    csvs = []
    for blk_id in blk_ids:
        i += 1
        blk_indir_sr = f"{indir_sr}/{blk_id}"
        blk_indir_vi = f"{indir_vi}/{blk_id}"
        blk_indir_dem = f"{indir_dem}/{blk_id}"
        #  blockmaps.tif.10m.align.candidate/2019/candidate
        candi_tif = f"{indir_cand}/{blk_id}_map.tif"
        tgt_tif = "%s/%s%s" % (tgt_indir, blk_id, tgt_suffix)
        if not file_util.exists(blk_indir_sr):
            raise ValueError(f"blk_indir_sr not exists: {blk_indir_sr}.")
        if not file_util.exists(blk_indir_vi):
            raise ValueError(f"blk_indir_vi not exists: {blk_indir_vi}.")
        if not file_util.exists(blk_indir_dem):
            raise ValueError(f"blk_indir_dem not exists: {blk_indir_dem}.")
        if not file_util.exists(tgt_tif):
            raise ValueError(f"tgt_tif not exists: {tgt_tif}")
        if not file_util.exists(candi_tif):
            raise ValueError(f"candi_tif not exists: {candi_tif}")

        logger.info(f"{i}/{cnt_blk}, tgt_tif: {tgt_tif}")
        out_csv = f"{outdir_csv}/{blk_id}.spacing.{spacing_pix}.csv"
        out_sample_tif = f"{outdir_tif}/{blk_id}.spacing.{spacing_pix}.tif"

        if not with_overwrite and file_util.exists(out_csv) and file_util.exists(out_sample_tif):
            logger.warning("out csv and tif exist, skip...")
        else:
            gen_system_pixels_multi_dir_agg.do(blk_id, blk_indir_sr, blk_indir_vi, blk_indir_dem,
                                               year, start_intv, end_intv,
                                               tgt_file=tgt_tif, candi_file=candi_tif, out_csv=out_csv,
                                               out_sample_tif=out_sample_tif, out_nodata=out_nodata, spacing_pix=spacing_pix)
        csvs.append(out_csv)
    if len(csvs) != cnt_blk:
        raise ValueError(f"csv cnt ({len(csvs)}) != cnt_blk ({cnt_blk})")
    if with_merge:
        data_util.merge_csv_and_write(csvs, out_csv_final, CHUNK_SIZE)


def main():
    parser = argparse.ArgumentParser(description="MPI - generate random pixels from block tiff files")
    parser.add_argument("-indir_sr",
                        "--indir_sr",
                        required=True,
                        help="base input dir of SR for tiles (the block names are the sub-directories)")
    parser.add_argument("-indir_vi",
                        "--indir_vi",
                        required=True,
                        help="base input dir of VI for tiles (the block names are the sub-directories)")
    parser.add_argument("-indir_dem",
                        "--indir_dem",
                        required=True,
                        help="base input dir of DEM for tiles (the block names are the sub-directories)")
    parser.add_argument("-indir_cand",
                        "--indir_cand",
                        required=True,
                        help="base input dir of candidates for tiles")
    parser.add_argument("-blk_ids",
                        "--blk_ids",
                        nargs='+',
                        required=True,
                        help="block ids: M_11")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-itgts",
                        "--indir_targets",
                        required=True,
                        help="base input dir for targets map")
    parser.add_argument("-tgt_suffix",
                        "--tgt_suffix",
                        required=True,
                        help="targets tif file suffix")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="year of samples")
    parser.add_argument("-start_intv",
                        "--start_intv",
                        required=False,
                        type=int,
                        default=CROP_START_INTV,
                        help="start interval of crop growing season")
    parser.add_argument("-end_intv",
                        "--end_intv",
                        required=False,
                        type=int,
                        default=CROP_END_INTV,
                        help="end interval of crop growing season")
    parser.add_argument("--with-merge",
                        dest="with_merge",
                        action='store_true',
                        help="whether to merge all csv files, default is False")
    parser.add_argument("-nodata",
                        "--nodata",
                        required=False,
                        default=const.Int16_NoData,
                        help="no data value")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    parser.add_argument("-spacing",
                        "--spacing_pix",
                        required=True,
                        type=int,
                        help="spacing of pixel for systematic sampling")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_sr = args.indir_sr
    indir_vi = args.indir_vi
    indir_dem = args.indir_dem
    indir_cand = args.indir_cand
    blk_ids = args.blk_ids
    outdir = args.outdir
    indir_targets = args.indir_targets
    tgt_suffix = args.tgt_suffix
    year = args.year
    start_intv = args.start_intv
    end_intv = args.end_intv
    with_merge = args.with_merge
    nodata = args.nodata
    with_overwrite = args.with_overwrite
    spacing_pix = args.spacing_pix

    do_parallel(blk_ids, indir_sr, indir_vi, indir_dem, indir_cand, outdir, indir_targets, tgt_suffix,
                year, start_intv, end_intv, with_merge, nodata, with_overwrite, spacing_pix)


if __name__ == '__main__':
    try:
        logger.info("batch_gen_system_pixels_blk_multi_dir_candi_agg starting...")
        begin_time = datetime.now()
        main()
        logger.info(
            "batch_gen_system_pixels_blk_multi_dir_candi_agg all done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
