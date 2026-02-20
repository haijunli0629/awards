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
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal, gdalconst

from awards.common import const, gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

max_uint_value = 65535


def unassigned_to_int(uint):
    return uint - max_uint_value if uint >= max_uint_value else uint


def run_batch_bak(files, outdir, with_overwrite=False):
    file_util.mkdir(outdir)
    cnt = len(files)
    i = 0
    for infile in files:
        i += 1
        if not file_util.exists(infile):
            logger.warning("rank: %s, %s/%s, infile not exists: %s, skip." % (rank, i, cnt, infile))
            continue

        logger.info("rank: %s, %s/%s, infile: %s" % (rank, i, cnt, infile))
        filename = file_util.get_filename_in_path(infile)
        outfile = "%s/%s" % (outdir, filename)
        if not with_overwrite:
            if file_util.exists(outfile):
                logger.warning("the target outfile exists, skip. file: %s" % outfile)
                continue

        arr = gdal_func.readFile2Arr1d(infile)

        df = pd.DataFrame()
        df['uint16'] = arr
        df['int16'] = df['uint16'].apply(unassigned_to_int)
        res = df['int16'].values
        logger.info(f"write outfile: {outfile}")
        gdal_func.writeArr2TifWithRefFile(infile, outfile, res, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData)


def run_batch(files, outdir, with_overwrite=False):
    file_util.mkdir(outdir)
    cnt = len(files)
    i = 0
    for infile in files:
        i += 1
        if not file_util.exists(infile):
            logger.warning("rank: %s, %s/%s, infile not exists: %s, skip." % (rank, i, cnt, infile))
            continue

        logger.info("rank: %s, %s/%s, infile: %s" % (rank, i, cnt, infile))
        filename = file_util.get_filename_in_path(infile)
        outfile = "%s/%s" % (outdir, filename)
        if not with_overwrite:
            if file_util.exists(outfile):
                logger.warning("the target outfile exists, skip. file: %s" % outfile)
                continue

        co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        options = gdal.TranslateOptions(format="GTiff", creationOptions=co, outputType=gdalconst.GDT_Int16)
        gdal.Translate(srcDS=infile, destName=outfile, options=options)


def do_parallel(indir, outdir, suffix=".tif", with_overwrite=False):
    files = file_util.list_files(indir, suffix=suffix, recursive=False)
    total_cnt = len(files)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(files)
    cur_files = arr_tiles[batch_idx_in_rank]
    run_batch(cur_files, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - convert Int16 to Byte")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-suffix",
                        "--suffix",
                        required=False,
                        help="suffix for input files")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix = args.suffix
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    if suffix is None:
        suffix = ".tif"

    do_parallel(indir, outdir, suffix, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_uint16_to_int16 starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_uint16_to_int16 all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
