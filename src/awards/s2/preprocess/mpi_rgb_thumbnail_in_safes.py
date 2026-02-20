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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import gdal_func
from awards.common.const import R10M
from awards.util import args_util, file_util, mpi_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
PATTERN = ".tif"


def run_batch(dirs, red, green, blue, outdir, outfile_suffix,
              resolution="10m", with_overwrite=False,
              widthPct=10, heightPct=10):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
        r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
        prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_SR_B02_{R10M}.tif")
        red_file = f"{r10m_outdir}/{prefix}_{red}_{resolution}.tif"
        green_file = f"{r10m_outdir}/{prefix}_{green}_{resolution}.tif"
        blue_file = f"{r10m_outdir}/{prefix}_{blue}_{resolution}.tif"

        filename = file_util.get_filename_in_path(red_file)
        outfile = outdir + "/" + filename.replace(f"{red}_{resolution}.tif", outfile_suffix)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile exist, skipping: %s" % outfile)
            continue

        gdal_func.gen_rgb_thumb(red_file, green_file, blue_file, outfile, widthPct, heightPct,
                                scaleParams=[0, 5000, 0, 255])
        logger.info(f"saved file: {outfile}")


def do_parallel(dirs, red, green, blue, outdir, outfile_suffix,
                with_overwrite=False, widthPct=10, heightPct=10):
    total_cnt = len(dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, red, green, blue, outdir, outfile_suffix, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir_list",
                        nargs='+',
                        required=True,
                        help="input dirs list of SAFE directory")
    parser.add_argument("-o",
                        "--outdir",
                        required=False,
                        help="outdir of thumbnails, default: $indir")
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

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_list = args.indir_list
    outdir = args.outdir
    red = args.red
    green = args.green
    blue = args.blue
    outfile_suffix = args.outfile_suffix
    with_overwrite = args.with_overwrite
    widthPct = args.widthPct
    heightPct = args.heightPct

    do_parallel(indir_list, red, green, blue, outdir, outfile_suffix,
                with_overwrite=with_overwrite, widthPct=widthPct, heightPct=heightPct)


if __name__ == '__main__':
    try:
        logger.info("mpi_rgb_thumbnail_in_safes starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_rgb_thumbnail_in_safes all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
