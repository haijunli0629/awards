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
from osgeo import gdal, gdalconst

from awards.basic_process import binary_sieve
from awards.common import const, func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(tiles, indir_pred, outdir_bin_corn, outdir_bin_soy, outdir_bin_corn_sieve, outdir_bin_soy_sieve,
              outdir_bin_corn_30m_npix, outdir_bin_soy_30m_npix, outdir_30m_cat, with_overwrite=False):
    res = 0.0003
    i = 1
    cnt = len(tiles)
    for tile in tiles:
        basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=Byte ' \
                                      '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '

        pred_file = f"{indir_pred}/{tile}.pred.tif"
        outfile_corn_bin = f"{outdir_bin_corn}/{tile}.pred.tif"
        outfile_soy_bin = f"{outdir_bin_soy}/{tile}.pred.tif"
        outfile_corn_bin_sieve = f"{outdir_bin_corn_sieve}/{tile}.pred.tif"
        outfile_soy_bin_sieve = f"{outdir_bin_soy_sieve}/{tile}.pred.tif"
        outfile_corn_npix = f"{outdir_bin_corn_30m_npix}/{tile}.30m.npix.tif"
        outfile_soy_npix = f"{outdir_bin_soy_30m_npix}/{tile}.30m.npix.tif"
        outfile_30m_cat = f"{outdir_30m_cat}/{tile}.30m.cat.tif"

        logger.info(f"{i}/{cnt}, conf: {tile}")
        if not with_overwrite and file_util.exists(outfile_corn_bin) and file_util.exists(outfile_soy_bin) \
                and file_util.exists(outfile_corn_npix) and file_util.exists(outfile_soy_npix) \
                and file_util.exists(outfile_30m_cat):
            logger.warning("all out files exist, skip....")
            continue

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.corn...")
        expression = "1 * (A == 1) + 0 * (A != 1)"
        cmd_args = f'-A "{pred_file}" --allBands=A --outfile="{outfile_corn_bin}" --calc="{expression}"'
        cmd = [basic_cmd + cmd_args]
        if not with_overwrite and file_util.exists(outfile_corn_bin):
            logger.warning(f"{outfile_corn_bin} exist, skip...")
        else:
            func.run_cmd(cmd, shell=True)

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.soy...")
        expression = "1 * (A == 2) + 0 * (A != 2)"
        cmd_args = f'-A "{pred_file}" --allBands=A --outfile="{outfile_soy_bin}" --calc="{expression}"'
        cmd = [basic_cmd + cmd_args]
        if not with_overwrite and file_util.exists(outfile_soy_bin):
            logger.warning(f"{outfile_soy_bin} exist, skip...")
        else:
            func.run_cmd(cmd, shell=True)

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.corn.sieve...")
        if not with_overwrite and file_util.exists(outfile_corn_bin_sieve):
            logger.warning(f"{outfile_corn_bin_sieve} exist, skip...")
        else:
            binary_sieve.do(outfile_corn_bin, threshold=180, neighbour=8, outfile=outfile_corn_bin_sieve)

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.soy.sieve...")
        if not with_overwrite and file_util.exists(outfile_soy_bin_sieve):
            logger.warning(f"{outfile_soy_bin_sieve} exist, skip...")
        else:
            binary_sieve.do(outfile_soy_bin, threshold=180, neighbour=8, outfile=outfile_soy_bin_sieve)

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.corn.30m.npix...")
        co = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        options = gdal.WarpOptions(options=['-overwrite'], creationOptions=co, format="GTiff",
                                   srcNodata=255, dstNodata=None, outputType=gdalconst.GDT_Byte, resampleAlg='sum',
                                   xRes=res, yRes=res)
        if not with_overwrite and file_util.exists(outfile_corn_npix):
            logger.warning(f"{outfile_corn_npix} exist, skip...")
        else:
            gdal.Warp(srcDSOrSrcDSTab=outfile_corn_bin_sieve, destNameOrDestDS=outfile_corn_npix, options=options)

        logger.info(f"{i}/{cnt}, conf: {tile}, bin.soy.30m.npix...")
        if not with_overwrite and file_util.exists(outfile_soy_npix):
            logger.warning(f"{outfile_soy_npix} exist, skip...")
        else:
            gdal.Warp(srcDSOrSrcDSTab=outfile_soy_bin_sieve, destNameOrDestDS=outfile_soy_npix, options=options)

        logger.info(f"{i}/{cnt}, conf: {tile}, cal as category map at 30-m...")
        # here, only use the majority rule to decide if a 30-m pixel (3x3 10-m pixel) is a mixed pixel
        #   because the majority rule is likely to happen in actual 30-m pixels
        # 12: mixed corn pixel, where there are [5, 9] 10-m corn pixels
        # 21: mixed soy pixel, where there are [5, 9) 10-m soy pixels
        # 33: corn/soy pixel that can not be mapped at 30-m level; those pixels are not mapped at 30-m, thus they
        #     are not involved in the stats
        expression = "1 * (A == 9) + 2 * (B == 9) + 12 * logical_and(A >= 5, A < 9) + 21 * logical_and(B >= 5, B < 9) + " \
                     "33 * logical_and(A + B > 0, A + B < 5)"
        cmd_args = f'-A "{outfile_corn_npix}" -B "{outfile_soy_npix}" --outfile="{outfile_30m_cat}" --calc="{expression}"'
        cmd = [basic_cmd + cmd_args]
        func.run_cmd(cmd, shell=True)

        i += 1


def do_parallel(tiles_list, indir_pred, outdir_bin_corn, outdir_bin_soy,  outdir_bin_corn_sieve, outdir_bin_soy_sieve,
                outdir_bin_corn_30m_npix, outdir_bin_soy_30m_npix, outdir_30m_cat, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_files = np.array(tiles_list)[batch_idx_in_rank]
    run_batch(cur_files, indir_pred, outdir_bin_corn, outdir_bin_soy, outdir_bin_corn_sieve, outdir_bin_soy_sieve,
              outdir_bin_corn_30m_npix, outdir_bin_soy_30m_npix, outdir_30m_cat, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-indir_pred",
                        "--indir_pred",
                        required=True,
                        help="e.g., pred.match.area")
    parser.add_argument("-outdir_bin_corn",
                        "--outdir_bin_corn",
                        required=True,
                        help="e.g., pred.match.area.bin.corn")
    parser.add_argument("-outdir_bin_soy",
                        "--outdir_bin_soy",
                        required=True,
                        help="e.g., pred.match.area.bin.soy")
    parser.add_argument("-outdir_bin_corn_sieve",
                        "--outdir_bin_corn_sieve",
                        required=True,
                        help="e.g., pred.match.area.bin.corn.sieve")
    parser.add_argument("-outdir_bin_soy_sieve",
                        "--outdir_bin_soy_sieve",
                        required=True,
                        help="e.g., pred.match.area.bin.soy.sieve")
    parser.add_argument("-outdir_bin_corn_30m_npix",
                        "--outdir_bin_corn_30m_npix",
                        required=True,
                        help="e.g., pred.match.area.bin.corn.sieve.30m.npix")
    parser.add_argument("-outdir_bin_soy_30m_npix",
                        "--outdir_bin_soy_30m_npix",
                        required=True,
                        help="e.g., pred.match.area.bin.soy.sieve.30m.npix")
    parser.add_argument("-outdir_30m_cat",
                        "--outdir_30m_cat",
                        required=True,
                        help="e.g., pred.match.area.30m.cat")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    indir_pred = args.indir_pred
    outdir_bin_corn = args.outdir_bin_corn
    outdir_bin_soy = args.outdir_bin_soy
    outdir_bin_corn_sieve = args.outdir_bin_corn_sieve
    outdir_bin_soy_sieve = args.outdir_bin_soy_sieve
    outdir_bin_corn_30m_npix = args.outdir_bin_corn_30m_npix
    outdir_bin_soy_30m_npix = args.outdir_bin_soy_30m_npix
    outdir_30m_cat = args.outdir_30m_cat
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    file_util.mkdir(outdir_bin_corn)
    file_util.mkdir(outdir_bin_soy)
    file_util.mkdir(outdir_bin_corn_sieve)
    file_util.mkdir(outdir_bin_soy_sieve)
    file_util.mkdir(outdir_bin_corn_30m_npix)
    file_util.mkdir(outdir_bin_soy_30m_npix)
    file_util.mkdir(outdir_30m_cat)

    do_parallel(tiles_list, indir_pred, outdir_bin_corn, outdir_bin_soy, outdir_bin_corn_sieve, outdir_bin_soy_sieve,
                outdir_bin_corn_30m_npix, outdir_bin_soy_30m_npix, outdir_30m_cat, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_resample_pred_30m_majority start...")
        main()
        logger.info("mpi_resample_pred_30m_majority done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
