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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(indir, subdir, cur_tiles, red, green, blue, outdir, outfile_suffix, with_overwrite=False,
              widthPct=10, heightPct=10):
    cnt = len(cur_tiles)
    i = 0
    if subdir is None:
        subdir = ""

    for tile in cur_tiles:
        i += 1
        input_dir = f"{indir}/{tile}/{subdir}"
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, tile))
        reds = sorted(file_util.list_files(input_dir, suffix=f"{red}.tif"))
        greens = sorted(file_util.list_files(input_dir, suffix=f"{green}.tif"))
        blues = sorted(file_util.list_files(input_dir, suffix=f"{blue}.tif"))

        num = len(reds)
        if len(greens) != num or len(blues) != num:
            raise ValueError(f"green or blues file count is not equal to red: {num}")

        num = len(reds)
        for idx in np.arange(num):
            red_file = reds[idx]
            green_file = greens[idx]
            blue_file = blues[idx]

            filename = file_util.get_filename_in_path(red_file)
            parts = filename.split(".")
            prefix = ".".join(parts[0:4])
            g_filename = file_util.get_filename_in_path(green_file)
            if not g_filename.startswith(prefix):
                raise ValueError(f"green file does not match the prefix: {prefix}")
            b_filename = file_util.get_filename_in_path(blue_file)
            if not b_filename.startswith(prefix):
                raise ValueError(f"blue file does not match the prefix: {prefix}")

            outfile = outdir + "/" + filename.replace(f"{red}.tif", outfile_suffix)
            if not with_overwrite and file_util.exists(outfile):
                logger.warning("outfile exist, skipping: %s" % outfile)
                continue

            gdal_func.gen_rgb_thumb(red_file, green_file, blue_file, outfile, widthPct, heightPct,
                                    scaleParams=[0, 5000, 0, 255])
            logger.info(f"saved file: {outfile}")


def do_parallel(indir, subdir, tiles_list, red, green, blue, outdir, outfile_suffix, with_overwrite=False,
                widthPct=10, heightPct=10):
    total_cnt = len(tiles_list)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles_list)
    run_batch(indir, subdir, cur_tiles, red, green, blue, outdir, outfile_suffix, with_overwrite,
              widthPct, heightPct)


def main():
    parser = argparse.ArgumentParser(description="MPI: generate rgb thumbnail, rgb default: NIR/SWIR1/R")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    parser.add_argument("-subdir",
                        "--subdir",
                        required=False,
                        nargs='?',
                        default="1m.10m",
                        help="subdir in degree tiles")
    parser.add_argument("-ofs",
                        "--outfile_suffix",
                        required=False,
                        default=".jpg",
                        help="suffix of output file")
    parser.add_argument("-widthPct",
                        "--widthPct",
                        required=False,
                        default="20",
                        help="width fraction of the input image size")
    parser.add_argument("-heightPct",
                        "--heightPct",
                        required=False,
                        default="20",
                        help="height fraction of the input image size")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-r",
                        "--red",
                        required=False,
                        default="B11",
                        help="red band, default: SWIR1")
    parser.add_argument("-g",
                        "--green",
                        required=False,
                        default="B08",
                        help="green band, default: NIR")
    parser.add_argument("-b",
                        "--blue",
                        required=False,
                        default="B04",
                        help="blue band, default: Red")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_tiles(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    subdir = args.subdir
    outdir = args.outdir
    red = args.red
    green = args.green
    blue = args.blue
    outfile_suffix = args.outfile_suffix
    with_overwrite = args.with_overwrite
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    widthPct = args.widthPct
    heightPct = args.heightPct

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, subdir, tiles_list, red, green, blue, outdir, outfile_suffix, with_overwrite,
                widthPct, heightPct)


if __name__ == '__main__':
    try:
        logger.info("mpi_rgb_thumbnail_deg starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_rgb_thumbnail_deg all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
