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
import os
import sys
import tempfile
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.postprocess.core import cal_prob_area_in_tile
from awards.util import args_util, data_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = "prob.10m.tif"


def run_batch(total_cnt, indir, tiles, out_csv, prob_limit, suffix=None):
    if suffix is None:
        suffix = SUFFIX
    cnt = len(tiles)
    tmp_out_csv_list = []
    i = 0
    for tile in tiles:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, tile))
        files = file_util.list_files_of(indir, prefix=tile, suffix=suffix, recursive=False)
        if len(files) == 0:
            raise ValueError("no file found indir (%s), tile (%s), suffix (%s)" % (indir, tile, suffix))

        infile = files[0]
        dirname, basename = os.path.split(out_csv)
        file_util.mkdir(dirname)
        tmp_out_csv = tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                                  suffix=const.SUFFIX_CSVTMP, dir=dirname).name

        cal_prob_area_in_tile.do(infile=infile, out_csv=tmp_out_csv, tile=tile, prob_limit=prob_limit)
        tmp_out_csv_list.append(tmp_out_csv)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, tmp_out_csv_list)
    _gather_and_write(send_obj, ROOT, total_cnt, out_csv)


def _gather_and_write(send_obj, root, total_cnt, out_csv):
    recv_obj = comm.gather(send_obj, root=root)
    if rank == root:
        logger.info("rank %s, sum up gathered statistics" % rank)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple_list = []
        for a_tup in recv_obj:
            tuple_list.append(a_tup)
            count += 1

        if count != rank_size:
            logger.error("count (%s) != rank_size (%s)" % (count, rank_size))

        # sort by rank
        tuple_list.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple_list]
        tmp_csv_list = [i[1] for i in tuple_list]
        csv_list = list(itertools.chain.from_iterable(tmp_csv_list))
        logger.debug("com_rank_list: %s" % rank_list)
        if len(csv_list) != total_cnt:
            raise ValueError("csv cnt (%s) != total_cnt (%s)" % (len(csv_list), total_cnt))
        data_util.merge_csv_and_write(csv_list, out_csv)

        logger.info("removing tmp_out_csv in ranks...")
        for csv in csv_list:
            file_util.rmdir(csv)


def do_parallel(indir, tiles, out_csv, prob_limit):
    total_cnt = len(tiles)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles)
    run_batch(total_cnt, indir, cur_tiles, out_csv, prob_limit)


def main():
    parser = argparse.ArgumentParser(description="calculate pixel areas by probability for all degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="prob tif suffix, default: prob.10m.tif")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-l",
                        "--prob_limit",
                        type=int,
                        required=False,
                        help="probability limit, default: 100 (for Byte values [0, 100])")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    out_csv = args.out_csv
    prob_limit = args.prob_limit

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do_parallel(indir, tiles_list, out_csv, prob_limit)


if __name__ == '__main__':
    try:
        logger.info("mpi_cal_prob_area starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cal_prob_area all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
