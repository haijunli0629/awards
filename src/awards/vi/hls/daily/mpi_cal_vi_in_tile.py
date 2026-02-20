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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.img import HlsBandImgSpace
from awards.util import args_util, file_util
from awards.vi.core import vi_common

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do_parallel(indir, outdir, tile, year, vi_list, with_overwrite):
    logger.info(f"indir: {indir}, outdir: {outdir}, tile: {tile}, vi: {vi_list}")
    nnir_files = sorted(file_util.list_files(indir, "Nnir.tif"))
    n = len(nnir_files)
    # HLS.D30.N34W117.2024.003.Nnir.tif
    basename = f"HLS.D30.{tile}.{year}"
    success = True
    tile_dir = indir
    for i, nnir_file in enumerate(nnir_files):
        filename = file_util.get_filename_in_path(nnir_file)
        doy = filename.split(".")[4]
        prefix = f"{basename}.{doy}."
        logger.info(f"{i+1}/{n}: prefix: {prefix}")

        blue = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_BLUE)
        green = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_GREEN)
        red = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_RED)
        re1 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_RED_EDGE_1)
        re2 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_RED_EDGE_2)
        re3 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_RED_EDGE_3)
        nir = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_NIR)
        nnir = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_NNIR)
        swir1 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_SWIR1)
        swir2 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_SWIR2)
        tir1 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_TIR1)
        tir2 = "%s/%s%s.tif" % (tile_dir, prefix, const.HLS_SR_TIR2)
        img_space = HlsBandImgSpace(blue=blue, green=green, red=red, re1=re1, re2=re2, re3=re3, nir=nir,
                                    nnir=nnir, swir1=swir1, swir2=swir2, tir1=tir1, tir2=tir2)
        success &= vi_common.cal_vi(img_space, vi_list, outdir, prefix,
                                    with_overwrite=with_overwrite, with_nnir_calc=True)


def add_parser():
    parser = argparse.ArgumentParser(description="MPI - cal VI in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for degree tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument('-y',
                        '--year',
                        help="year of composite, default is 2019",
                        required=False)
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument('-vi',
                        '--vi_list',
                        nargs='+',
                        type=str,
                        help='vi_list, for example: NDVI NBR',
                        required=False)
    return parser


def main():
    parser = add_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    tile = args.tile
    year = args.year
    with_overwrite = args.with_overwrite
    vi_list = args.vi_list

    if vi_list is None:
        vi_list = const.VI_BAND_LIST
    else:
        for vi in vi_list:
            if vi not in const.VI_BAND_LIST:
                raise ValueError("unknown VI: %s, supported band list: %s" % (vi, const.VI_BAND_LIST))
        logger.warning("only cal for VIs: %s" % vi_list)

    do_parallel(indir, outdir, tile, year, vi_list, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_cal_vi_in_tile starting...")
        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_cal_vi_in_tile done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)
