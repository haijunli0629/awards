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
from awards.util import file_util, mpi_util, nb_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

PERCENTILES = [10, 25, 50, 75, 90, 95]


def run_batch(tifs, out_csv):
    cnt = len(tifs)
    i = 0
    tmp_df = pd.DataFrame(columns=['id', 'frac_valid', 'oa',
                                   'min', 'max', 'median', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95'])
    for tif in tifs:
        i += 1
        logger.info(f"{rank}/{rank_size}, {i}/{cnt}, tile: {tif}")
        idx = file_util.get_filename_in_path(tif).split(".")[0]
        arr = gdal_func.readFile2Arr1d(tif)
        arr = np.where(arr == 0, np.nan, arr)

        if i == 5:
            a = 1

        n_rows = len(arr)
        n_valid = np.count_nonzero(~np.isnan(arr))
        fraction = (n_valid / n_rows * 100)#.round(1)

        # 130-300, correct classification; 310; incorrect classification
        cnt_tgt = np.sum((arr >= 130) & (arr <= 310))
        cnt_misc = np.sum(arr == 310)

        per_vals = []
        if n_valid == 0 or (cnt_tgt == cnt_misc):
            fraction = 0
            min_val = 0
            max_val = 0
            median_val = 0
            oa = 0
            for per in PERCENTILES:
                per_vals.append(0)
        else:
            # 310 is excluded for stats; i.e., the earliest DOY is only measured for correctly classified pixels
            arr = np.where(arr == 310, np.nan, arr)
            for per in PERCENTILES:
                val = nb_util.nan_percentile_1d_with_method(a=arr, q=per, method='nearest')
                val = int(val)#.round()  # get quantile value in VI
                per_vals.append(val)

            min_val = int(np.nanmin(arr))
            max_val = int(np.nanmax(arr))
            median_val = int(np.nanmedian(arr))
            oa = (cnt_tgt - cnt_misc) / cnt_tgt

        row = [idx, fraction, oa, min_val, max_val, median_val] + per_vals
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
        # if file_util.exists(out_csv):
        #     logger.warning(f"out_csv exist, skip: {out_csv}")
        # else:
        df.to_csv(out_csv, index=False, header=True, sep=',', float_format="%.3f")
        # df.to_csv(out_csv, index=False, header=True, sep=',')


def do_parallel(clz, indir, out_csv):
    # indir = f"/gpfs/glad1/Haijun/data/sentinel-2/usa.can/10d.10m/2022.nbar.med.comp.geo.deg.fill.met.pred.agg/3years.19-21/earliest.doy.add.train.nat/cnty.{clz}"
    # # indir = f"/gpfs/glad1/Haijun/data/sentinel-2/usa.can/10d.10m/2022.nbar.med.comp.geo.deg.fill.met.pred.agg/3years.19-21/earliest.doy.add.train.nat/test.cnty.{clz}"
    # out_csv = f"/gpfs/glad1/Haijun/data/sentinel-2/usa.can/10d.10m/2022.nbar.med.comp.geo.deg.fill.met.pred.agg/3years.19-21/earliest.doy.add.train.nat/cnty.stats.{clz}.csv"

    # indir =   f"Z:/data/sentinel-2/usa.can/10d.10m/2022.nbar.med.comp.geo.deg.fill.met.pred.agg/3years.19-21/earliest.doy.add.train.nat/test.cnty.{clz}"
    # out_csv = f"Z:/data/sentinel-2/usa.can/10d.10m/2022.nbar.med.comp.geo.deg.fill.met.pred.agg/3years.19-21/earliest.doy.add.train.nat/cnty.stats.{clz}.csv"

    tifs = file_util.list_files(root=indir, suffix=".tif", recursive=False)

    total_cnt = len(tifs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(tifs)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, out_csv)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-c",
                        "--clz",
                        required=True,
                        help="class, corn/soy")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    clz = args.clz
    indir = args.indir
    out_csv = args.out_csv

    do_parallel(clz, indir, out_csv)


if __name__ == '__main__':
    try:
        logger.info("mpi_cnty_earliest_doy_stats starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cnty_earliest_doy_stats all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
