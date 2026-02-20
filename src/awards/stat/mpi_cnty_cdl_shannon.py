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

from awards.common import gdal_func
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

# Konduri, V.S., Kumar, J., Hargrove, W.W., Hoffman, F.M. and Ganguly, A.R., 2020. Mapping crops within the growing
# season across the United States. Remote Sensing of Environment, 251, p.112048.
# https://www.sciencedirect.com/science/article/pii/S0034425720304181?via%3Dihub#s0025

def run_batch(tgt_codes, tifs, out_csv):
    cnt = len(tifs)
    i = 0
    cols = ["id", "cnt_all", "cnt_crop"] + list(tgt_codes) + ['s_index']
    tmp_df = pd.DataFrame(columns=cols)

    for tif in tifs:
        i += 1
        logger.info(f"{rank}/{rank_size}, {i}/{cnt}, tile: {tif}")
        idx = file_util.get_filename_in_path(tif).split(".")[0]
        arr = gdal_func.readFile2Arr1d(tif)

        unique, counts = np.unique(arr, return_counts=True)
        val_cnts = dict(zip(unique, counts))

        cnt_crop = 0
        for code in tgt_codes:
            if code in val_cnts:
                val = val_cnts[code]
                cnt_crop += val

        cnt_all = len(arr)
        row = [idx, cnt_all, cnt_crop]

        s_p = 0
        s_ps = []

        for code in tgt_codes:
            if code in val_cnts:
                val = val_cnts[code]
                p = val / cnt_crop
                tmp_s = p * np.log(p)
            else:
                val = 0
                tmp_s = 0
            row.append(val)
            s_p += tmp_s
            s_ps.append(s_p)

        s_index = -s_p
        row.append(s_index)
        tmp_df.loc[len(tmp_df)] = row


    send_obj = (rank, tmp_df)
    recv_obj = comm.gather(send_obj, root=ROOT)
    if rank == ROOT:
        logger.info("rank %s, sum up gathered statistics" % rank)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple = []
        for a_tup in recv_obj:
            tuple.append(a_tup)
            count += 1

        if count != rank_size:
            logger.error("count (%s) != rank_size (%s)" % (count, rank_size))

        # sort by rank
        tuple.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple]
        df_list = [i[1] for i in tuple]
        df = pd.concat(df_list, ignore_index=True)
        logger.info(f"output to csv: {out_csv}")
        # df.to_csv(out_csv, index=False, header=True, sep=',', float_format="%.3f")
        df.to_csv(out_csv, index=False, header=True, sep=',')


def do_parallel(crop_code_csv, indir, out_csv):
    df = pd.read_csv(crop_code_csv)
    tgt_codes = sorted(df['Codes'].values)
    tifs = file_util.list_files(root=indir, suffix=".tif", recursive=False)

    total_cnt = len(tifs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(tifs)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(tgt_codes, arr_cur, out_csv)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-csv",
                        "--csv",
                        required=True,
                        help="crop code csv")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of tif files")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv = args.csv
    indir = args.indir
    out_csv = args.out_csv

    do_parallel(csv, indir, out_csv)


if __name__ == '__main__':
    try:
        logger.info("mpi_cnty_cdl_shannon starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cnty_cdl_shannon all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
