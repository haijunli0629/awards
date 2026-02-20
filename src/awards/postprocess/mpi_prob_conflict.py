#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import itertools
import logging
import os
import sys
import tempfile
from datetime import datetime

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const, gdal_func
from awards.util import args_util, data_util, file_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do_parallel(indir_corn, indir_soy, tiles_list, out_csv, with_overwrite=False):
    total_cnt = len(tiles_list)  # number of batches
    cur_tiles = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, tiles_list)
    run_batch(total_cnt, indir_corn, indir_soy, cur_tiles, out_csv, with_overwrite)


def run_batch(total_cnt, indir_corn, indir_soy, tiles, out_csv, with_overwrite=False):
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning("out_csv (%s) exists, skipping..." % out_csv)
        return

    cnt = len(tiles)
    tmp_out_csv_list = []
    for i, tile in enumerate(tiles, start=1):
        logger.info("rank: %s/%s, %s/%s, extract tile: %s" % (rank, rank_size, i, cnt, tile))
        corn_prob = f"{indir_corn}/{tile}.prob.tif"
        soy_prob = f"{indir_soy}/{tile}.prob.tif"
        df = pd.DataFrame()
        df['corn'] = gdal_func.readFile2Arr1d(corn_prob)
        df['soy'] = gdal_func.readFile2Arr1d(soy_prob)

        mask_corn_gt = df["corn"] > df["soy"]
        mask_soy_gt = df["soy"] > df["corn"]
        mask_equal = (df["corn"] == df["soy"]) & (df["corn"] > 0)

        df_tmp = df[(df["corn"] == df["soy"]) & (df["corn"] > 0)]
        a = df_tmp.head(1000)

        cnt_corn_gt = mask_corn_gt.sum()
        cnt_soy_gt = mask_soy_gt.sum()
        cnt_eq = mask_equal.sum()
        cnt_all = len(df)

        pct_corn_gt = cnt_corn_gt / cnt_all
        pct_soy_gt = cnt_soy_gt / cnt_all
        pct_eq = cnt_eq / cnt_all

        cols = ['tile', 'cnt_all', 'cnt_corn_gt', 'cnt_soy_gt', 'cnt_eq', 'pct_corn_gt', 'pct_soy_gt', 'pct_eq']
        df_res = pd.DataFrame(columns=cols)
        df_res.loc[len(df_res)] = [tile, cnt_all, cnt_corn_gt, cnt_soy_gt, cnt_eq, pct_corn_gt, pct_soy_gt, pct_eq]

        dirname, basename = os.path.split(out_csv)
        file_util.mkdir(dirname)
        tmp_out_csv = tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                                  suffix=const.SUFFIX_CSVTMP, dir=dirname).name
        df_res.to_csv(tmp_out_csv, index=False, header=True, sep=',', float_format='%.6f')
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


def main():
    parser = argparse.ArgumentParser(description="MPI: calculate pixel areas by probability for one input file")
    parser.add_argument("-indir_corn",
                        "--indir_corn",
                        required=True,
                        help="input dir")
    parser.add_argument("-indir_soy",
                        "--indir_soy",
                        required=True,
                        help="input dir")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_corn = args.indir_corn
    indir_soy = args.indir_soy
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    out_csv = args.out_csv
    with_overwrite = args.with_overwrite

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do_parallel(indir_corn, indir_soy, tiles_list, out_csv, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_prob_conflict starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_prob_conflict all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)
