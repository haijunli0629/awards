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
import sys
from datetime import datetime

from awards.ard.const import CROP_END_INTV, CROP_START_INTV
from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util
from awards.vi.core.vi_common import cal_evi_by_arr, cal_ndvi_by_arr, cal_ndwi_by_arr, cal_nirv_by_arr, cal_swsw_by_arr

logger = logging.getLogger(__name__)


def run_batch(indir, outdir, vi_list, ard_ids, infile_prefix="", with_overwrite=False):
    all_files = []
    if ard_ids is not None:
        for idx in ard_ids:
            infile = f"{indir}/{infile_prefix}{idx}.tif"
            all_files.append([infile])
    else:
        suffix = ".tif"
        logger.info(f"list_files by suffix: {suffix}, indir: {indir}")
        files = file_util.list_files(indir, suffix, recursive=False)
        if len(files) == 0:
            raise ValueError("no files found by suffix (%s) in dir (%s), skip." % (suffix, indir))
        all_files.append(files)

    all_files = list(itertools.chain.from_iterable(all_files))
    for infile in all_files:
        logger.info(f"read infile: {infile}")
        info = ImgBasicInfo(infile)
        blue = gdal_func.readFile2Arr1d(infile, bandIndex=1)
        # green = gdal_func.readFile2Arr1d(infile, bandIndex=2)
        red = gdal_func.readFile2Arr1d(infile, bandIndex=3)
        nir = gdal_func.readFile2Arr1d(infile, bandIndex=4)
        swir1 = gdal_func.readFile2Arr1d(infile, bandIndex=5)
        swir2 = gdal_func.readFile2Arr1d(infile, bandIndex=6)

        filename = file_util.get_filename_in_path(infile)
        prefix = filename.replace(".tif", '')

        # swsw
        if const.VI_SWSW in vi_list:
            logger.info("cal VI_SWSW...")
            outfile = f"{outdir}/{prefix}.{const.VI_SWSW}.tif"
            cal_swsw_by_arr(info, swir1=swir1, swir2=swir2, outfile=outfile, with_overwrite=with_overwrite)
        # ndvi
        if const.VI_NDVI in vi_list:
            logger.info("cal VI_NDVI...")
            outfile = f"{outdir}/{prefix}.{const.VI_NDVI}.tif"
            cal_ndvi_by_arr(info, red=red, nir=nir, outfile=outfile, with_overwrite=with_overwrite)
        # evi
        if const.VI_EVI in vi_list:
            logger.info("cal VI_EVI...")
            outfile = f"{outdir}/{prefix}.{const.VI_EVI}.tif"
            cal_evi_by_arr(info, blue=blue, red=red, nir=nir, outfile=outfile, with_overwrite=with_overwrite)
        # ndwi
        if const.VI_NDWI in vi_list:
            logger.info("cal VI_NDWI...")
            outfile = f"{outdir}/{prefix}.{const.VI_NDWI}.tif"
            cal_ndwi_by_arr(info, nir=nir, swir1=swir1, outfile=outfile, with_overwrite=with_overwrite)
        # nirv
        if const.VI_NIRv in vi_list:
            logger.info("cal VI_NIRv...")
            outfile = f"{outdir}/{prefix}.{const.VI_NIRv}.tif"
            cal_nirv_by_arr(info, red=red, nir=nir, outfile=outfile, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - cal VI in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for degree tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="year")
    parser.add_argument('-vi',
                        '--vi_list',
                        nargs='+',
                        type=str,
                        help='vi_list, for example: NDVI NDWI',
                        required=False)
    parser.add_argument("-start_intv",
                        "--start_intv",
                        required=False,
                        type=int,
                        default=CROP_START_INTV,
                        help="starting 16-d intervals")
    parser.add_argument("-end_intv",
                        "--end_intv",
                        required=False,
                        type=int,
                        default=CROP_END_INTV,
                        help="end 16-d intervals")
    parser.add_argument("-infile_prefix",
                        "--infile_prefix",
                        required=False,
                        default="",
                        help="input file suffix")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    vi_list = args.vi_list
    year = args.year
    start_intv = args.start_intv
    end_intv = args.end_intv
    infile_prefix = args.infile_prefix

    if vi_list is None:
        vi_list = const.VI_BAND_LIST
    else:
        for vi in vi_list:
            if vi not in const.VI_BAND_LIST:
                raise ValueError("unknown VI: %s, supported band list: %s" % (vi, const.VI_BAND_LIST))
        logger.warning("only cal for VIs: %s" % vi_list)

    # read SR and VIs
    ard_ids = []
    for intv in range(start_intv, end_intv + 1):
        ard_id = (year - 1980) * 23 + intv
        ard_ids.append(ard_id)

    run_batch(indir, outdir, vi_list, ard_ids, infile_prefix, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("cal_vi_in_tile starting...")
        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("cal_vi_in_tile done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
