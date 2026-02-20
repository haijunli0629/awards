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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const, func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(tiles, indir, outdir, with_overwrite=False):
    res = 0.0003
    i = 1
    cnt = len(tiles)
    for tile in tiles:
        basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=Byte ' \
                                      '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
        infile = f"{indir}/{tile}.30m.cat.tif"
        outfile = f"{outdir}/{tile}.30m.cat.bin.tif"

        logger.info(f"{i}/{cnt}, conf: {tile}")
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("out files exist, skip....")
            continue

        logger.info(f"{i}/{cnt}, conf: {tile}, cal as category map at 30-m...")
        # here, only use the majority rule to decide if a 30-m pixel (3x3 10-m pixel) is a mixed pixel
        #   because the majority rule is likely to happen in actual 30-m pixels
        # 12: mixed corn pixel, where there are [5, 9] 10-m corn pixels
        # 21: mixed soy pixel, where there are [5, 9) 10-m soy pixels
        # 33: corn/soy pixel that can not be mapped at 30-m level; those pixels are not mapped at 30-m, thus they
        #     are not involved in the stats
        expression = "1 * logical_or(A == 1, A == 12) + 2 * logical_or(A == 2, A == 21) + 0 * logical_or(A == 0, A == 33) "
        cmd_args = f'-A "{infile}" --outfile="{outfile}" --calc="{expression}"'
        cmd = [basic_cmd + cmd_args]
        func.run_cmd(cmd, shell=True)

        i += 1


def do_parallel(tiles_list, indir, outdir, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_files = np.array(tiles_list)[batch_idx_in_rank]
    run_batch(cur_files, indir, outdir, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="e.g., pred.match.area")
    parser.add_argument("-outdir",
                        "--outdir",
                        required=True,
                        help="e.g., pred.match.area.bin.corn")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    indir = args.indir
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    file_util.mkdir(outdir)

    do_parallel(tiles_list, indir, outdir, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_resample_pred_30m_majority_bin start...")
        main()
        logger.info("mpi_resample_pred_30m_majority_bin done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
