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
from osgeo import gdal

from awards.common import func, gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def _clip(infile, shapefile, outfile, xRes, yRes, with_overwrite):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    logger.debug("clippping, infile: %s, shapefile: %s, outfile: %s" % (infile, shapefile, outfile))
    func.mkdir_for_file(outfile)
    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates_shp(shapefile)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    # options = gdal.WarpOptions(cropToCutline=True, cutlineDSName=shapefile,
    options = gdal.WarpOptions(cutlineDSName=shapefile,
                               outputBounds=(xmin, ymin, xmax, ymax),
                               xRes=xRes, yRes=yRes,
                               options=['-overwrite'], creationOptions=co, targetAlignedPixels=True)
    gdal.Warp(srcDSOrSrcDSTab=infile, destNameOrDestDS=outfile, options=options)


def run_batch(shps, infile, base_outdir, suffix=".tif", xRes=None, yRes=None, with_overwrite=False):
    cnt = len(shps)
    i = 0
    for shp in shps:
        i += 1
        logger.info("rank: %s, %s/%s, clip by shp: %s" % (rank, i, cnt, shp))
        shp_name = file_util.get_filename_in_path(shp).replace(".shp", "")
        outfile = f"{base_outdir}/{shp_name}{suffix}"
        _clip(infile, shp, outfile, xRes, yRes, with_overwrite)


def do_parallel(shp_dir, infile, base_outdir, suffix, xRes, yRes, with_overwrite=False):
    shps = file_util.list_files(shp_dir, ".shp", recursive=False)

    total_cnt = len(shps)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(shps)
    arr_cur_shps = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur_shps, infile, base_outdir, suffix, xRes, yRes, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip mosaic by shapefiles indir")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="infile")
    parser.add_argument("-shp_dir",
                        "--shp_dir",
                        required=True,
                        help="input dir for shapefiles")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        default=".tif",
                        help="suffix")
    parser.add_argument("-xRes",
                        "--xRes",
                        required=True,
                        type=float,
                        help="xRes")
    parser.add_argument("-yRes",
                        "--yRes",
                        required=True,
                        type=float,
                        help="yRes")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    shp_dir = args.shp_dir
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    suffix = args.suffix
    xRes = args.xRes
    yRes = args.yRes

    file_util.mkdir(outdir)

    do_parallel(shp_dir, infile, outdir, suffix, xRes, yRes, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_raster_by_shps_tap starting...")
        begin_time = datetime.now()

        main()

        logger.info("mpi_clip_raster_by_shps_tap all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
