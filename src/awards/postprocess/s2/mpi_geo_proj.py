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
import shutil
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import geo_proj
from awards.common import const
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(tiles, base_indir, base_outdir, composite_rule, resolution, band_list,
              with_overwrite=False):
    cnt = len(tiles)
    i = 0
    for tile in tiles:
        i += 1
        indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
        if not file_util.exists(indir):
            logger.error("rank: %s, %s/%s, indir not exists: %s, skip." % (rank, i, cnt, indir))
            continue

        logger.info("rank: %s, %s/%s, indir: %s, " % (rank, i, cnt, indir))
        outdir = "%s/%s/%s" % (base_outdir, tile, composite_rule)
        file_util.mkdir(outdir)

        files = []
        for band in band_list:
            band_files = file_util.list_files(indir, "%s.tif" % band, recursive=False)
            if len(band_files) == 0:
                logger.warning("no files find in dir (%s) of band (%s)" % (indir, band))
                continue
            files.append(band_files)

        logger.debug("rank: %s, %s/%s, reproject for band files" % (rank, i, cnt))
        all_files = list(itertools.chain.from_iterable(files))
        for file in all_files:
            infile = file
            filename = file_util.get_filename_in_path(infile)
            outfile = "%s/%s" % (outdir, filename)
            if not with_overwrite and file_util.exists(outfile):
                logger.warning("outfile (%s) exists, skip. ", outfile)
                continue
            else:
                geo_proj.do(infile, resolution, outfile)

        flag_files = file_util.list_files(indir, ".success", recursive=False)
        logger.debug("rank: %s, %s/%s, cp flag files: %s, " % (rank, i, cnt, flag_files))
        for flag in flag_files:
            shutil.copy(flag, outdir + "/")

        file_util.touch_newest_flag(outdir, const.SUFFIX_GEO_SUCCESS)


def do_parallel(base_indir, base_outdir, composite_rule, resolution, tiles_list, band_list, with_overwrite):
    total_cnt = len(tiles_list)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(tiles_list)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, base_indir, base_outdir, composite_rule, resolution, band_list, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI - convert to geographic project")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    rule = args.rule
    resolution = args.resolution
    band_list = args.band_list
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar

    if rule is None:
        rule = "1m.10m"
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)
    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, outdir, rule, resolution, tiles_list, band_list, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_geo_proj starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_geo_proj all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")        
    except Exception as e:
        logger.exception(e)
        exit(-1)
