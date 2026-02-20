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
import os
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.img import S2BandImgSpace
from awards.util import args_util, file_util, mpi_util
from awards.util.rs_file_util import S2SafeDirUtil
from awards.vi.core import vi_common

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def _build_band_name(band, band_prefix, band_suffix):
    res = band
    if band_prefix is not None:
        res = f"{band_prefix}{res}"
    if band_suffix is not None:
        res = f"{res}{band_suffix}"
    return res


def run_batch(dirs, vi_list, resolution, band_prefix, band_suffix, with_overwrite=False, with_nbar=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s" % (rank, i, cnt, safe_dir))
        subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
        indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, resolution)

        prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(indir, suffix=f"_AOT_{resolution}.jp2")
        if with_nbar:
            prefix = prefix + '_' + const.NBAR_PREFIX
        outdir = indir + "/out"

        blue = f"{outdir}/{prefix}_{_build_band_name(const.S2_BLUE, band_prefix, band_suffix)}_{resolution}.tif"
        green = f"{outdir}/{prefix}_{_build_band_name(const.S2_GREEN, band_prefix, band_suffix)}_{resolution}.tif"
        red = f"{outdir}/{prefix}_{_build_band_name(const.S2_RED, band_prefix, band_suffix)}_{resolution}.tif"
        re1 = f"{outdir}/{prefix}_{_build_band_name(const.S2_RED_EDGE_1, band_prefix, band_suffix)}_{resolution}.tif"
        re2 = f"{outdir}/{prefix}_{_build_band_name(const.S2_RED_EDGE_2, band_prefix, band_suffix)}_{resolution}.tif"
        re3 = f"{outdir}/{prefix}_{_build_band_name(const.S2_RED_EDGE_3, band_prefix, band_suffix)}_{resolution}.tif"
        nir = f"{outdir}/{prefix}_{_build_band_name(const.S2_NIR, band_prefix, band_suffix)}_{resolution}.tif"
        swir1 = f"{outdir}/{prefix}_{_build_band_name(const.S2_SWIR1, band_prefix, band_suffix)}_{resolution}.tif"
        swir2 = f"{outdir}/{prefix}_{_build_band_name(const.S2_SWIR2, band_prefix, band_suffix)}_{resolution}.tif"

        success = True
        s2img = S2BandImgSpace(blue=blue, green=green, red=red, re1=re1, re2=re2, re3=re3, nir=nir,
                               swir1=swir1, swir2=swir2)
        success &= vi_common.cal_vi(s2img, vi_list, outdir,
                                    outfile_prefix="%s_" % prefix,
                                    outfile_suffix="_%s.tif" % resolution,
                                    with_overwrite=with_overwrite)
        if success:
            file_util.touch_newest_flag(outdir, suffix=const.SUFFIX_VI_SUCCESS)


def do_parallel(dirs, vi_list, resolution, band_prefix=None, band_suffix=None, with_overwrite=False, with_nbar=False):
    total_cnt = len(dirs)  # number of batches
    cur_dirs = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, dirs)
    run_batch(cur_dirs, vi_list, resolution, band_prefix, band_suffix, with_overwrite, with_nbar)


def main():
    parser = argparse.ArgumentParser(description="process for SAFE list")
    parser.add_argument("-i",
                        "--indir_list",
                        nargs='+',
                        required=True,
                        help="input dirs list of SAFE directory")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-vi',
                        '--vi_list',
                        nargs='+',
                        type=str,
                        help='vi_list, for example: NDVI NBR',
                        required=False)
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_with_nbar(parser)
    args_util.add_arg_for_band_prefix_suffix(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_list = args.indir_list
    resolution = args.resolution
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    vi_list = args.vi_list

    band_prefix = args.band_prefix
    band_suffix = args.band_suffix

    if vi_list is None:
        vi_list = const.VI_BAND_LIST
    else:
        for vi in vi_list:
            if vi not in const.VI_BAND_LIST:
                raise ValueError("unknown VI: %s, supported band list: %s" % (vi, const.VI_BAND_LIST))
        logger.warning("only cal for VIs: %s" % vi_list)

    do_parallel(indir_list, vi_list, resolution, band_prefix, band_suffix, with_overwrite, with_nbar)


if __name__ == '__main__':
    try:
        logger.info("mpi_cal_vi_in_safes starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cal_vi_in_safes all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
