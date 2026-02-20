#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(infile, maskfile, outfile, with_overwrite=False, gdal_type="Int16", tgt_code=1, no_data=0):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return
    func.mkdir_for_file(outfile)
    basic_cmd = f'gdal_calc.py --overwrite --quiet --format=gtiff --type={gdal_type} --NoDataValue={no_data} ' \
                '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
    cmd_args = f'-A {maskfile} -B {infile} --outfile={outfile} --calc="(A != {tgt_code}) * 0 + (A == {tgt_code}) * B"'
    cmd = [basic_cmd + cmd_args]
    logger.info(f"cmd: {cmd}")
    func.run_cmd(cmd, shell=True)


def run_batch(indir, maskdir, outdir, cur_tiles, infile_suffix, maskfile_suffix, outfile_suffix, with_overwrite,
              gdal_type="Int16", tgt_code=1, no_data=0):
    i = 0
    cnt = len(cur_tiles)
    for tile in cur_tiles:
        i += 1
        logger.info(f"rank: {rank}/{rank_size}, {i}/{cnt}, tile: {tile}")
        infile = f"{indir}/{tile}{infile_suffix}"
        maskfile = f"{maskdir}/{tile}{maskfile_suffix}"
        outfile = f"{outdir}/{tile}{outfile_suffix}"

        logger.info(f"{i}/{cnt}, infile: {infile}, maskfile: {maskfile}, outfile: {outfile}")
        do(infile, maskfile, outfile, with_overwrite, gdal_type, tgt_code, no_data)


def do_parallel(indir, maskdir, outdir, tiles_list, infile_suffix, maskfile_suffix, outfile_suffix,
                with_overwrite=False, gdal_type="Int16", tgt_code=1, no_data=0):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_tiles = np.array(tiles_list)[batch_idx_in_rank]
    run_batch(indir, maskdir, outdir, cur_tiles, infile_suffix, maskfile_suffix, outfile_suffix, with_overwrite,
              gdal_type, tgt_code, no_data)


def main():
    parser = argparse.ArgumentParser(description="convert probability layer to classes by thresholds with class mask")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-m",
                        "--maskdir",
                        required=True,
                        help="input dir of mask")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-infile_suffix",
                        "--infile_suffix",
                        default=".tif",
                        required=False,
                        help="infile_suffix")
    parser.add_argument("-maskfile_suffix",
                        "--maskfile_suffix",
                        default=".tif",
                        required=False,
                        help="maskfile_suffix")
    parser.add_argument("-outfile_suffix",
                        "--outfile_suffix",
                        default=".tif",
                        required=False,
                        help="outfile_suffix")
    parser.add_argument("-gdal_type",
                        "--gdal_type",
                        default="Int16",
                        required=False,
                        help="gdal_type")
    parser.add_argument("-tgt_code",
                        "--tgt_code",
                        default=1,
                        type=int,
                        required=False,
                        help="tgt_code")
    parser.add_argument("-no_data",
                        "--no_data",
                        default=0,
                        type=int,
                        required=False,
                        help="no_data")
    args_util.add_arg_for_tiles(parser)
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    maskdir = args.maskdir
    outdir = args.outdir
    infile_suffix = args.infile_suffix
    maskfile_suffix = args.maskfile_suffix
    outfile_suffix = args.outfile_suffix
    gdal_type = args.gdal_type
    tgt_code = args.tgt_code
    no_data = args.no_data

    with_overwrite = args.with_overwrite
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do_parallel(indir, maskdir, outdir, tiles_list, infile_suffix, maskfile_suffix, outfile_suffix, with_overwrite,
                gdal_type, tgt_code, no_data)


if __name__ == '__main__':
    try:
        logger.info("mpi_mask_deg starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_mask_deg all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
