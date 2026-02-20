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


def run_batch(tifs, out_csv):
    cnt = len(tifs)
    i = 0
    vals = list(range(0, 10)) + [255]
    cols = ['tile'] + vals
    tmp_df = pd.DataFrame(columns=cols)
    for tif in tifs:
        i += 1
        logger.info(f"{rank}/{rank_size}, {i}/{cnt}, tile: {tif}")
        idx = file_util.get_filename_in_path(tif).split(".")[0]
        arr = gdal_func.readFile2Arr1d(tif)

        unique, counts = np.unique(arr, return_counts=True)
        val_cnts_dict = dict(zip(unique, counts))

        cnts = []
        for per in vals:
            if per in val_cnts_dict:
                per_val = val_cnts_dict[per]
            else:
                per_val = 0
            cnts.append(per_val)

        row = [idx] + cnts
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
        df.to_csv(out_csv, index=False, header=True, sep=',', float_format="%.0f")
        # df.to_csv(out_csv, index=False, header=True, sep=',')


def do_parallel(indir, out_csv):
    # indir = f"/gpfs/glad1/Haijun/data/sentinel-2/usa.can/10d.10m/{year}.nbar.med.comp.geo.deg.fill.met.pred.agg/met_dem.13-30.p0.002.n0.008.feat.simp.tuned.merge.tx.nat.v2/pred.match.area.bin.{clz}.30m.npix"
    # out_csv = f"/gpfs/glad1/Haijun/data/sentinel-2/usa.can/10d.10m/{year}.nbar.med.comp.geo.deg.fill.met.pred.agg/met_dem.13-30.p0.002.n0.008.feat.simp.tuned.merge.tx.nat.v2/pred.match.area.bin.{clz}.30m.npix.stat.csv"

    # indir   = f"Z:/data/sentinel-2/usa.can/10d.10m/{year}.nbar.med.comp.geo.deg.fill.met.pred.agg/met_dem.13-30.p0.002.n0.008.feat.simp.tuned.merge.tx.nat.v2/pred.match.area.bin.{clz}.30m.npix.test"
    # out_csv = f"Z:/data/sentinel-2/usa.can/10d.10m/{year}.nbar.med.comp.geo.deg.fill.met.pred.agg/met_dem.13-30.p0.002.n0.008.feat.simp.tuned.merge.tx.nat.v2/pred.match.area.bin.{clz}.30m.npix.csv"


    tifs = file_util.list_files(root=indir, suffix=".tif", recursive=False)

    total_cnt = len(tifs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_tiles = np.asarray(tifs)
    arr_cur = arr_tiles[batch_idx_in_rank]
    run_batch(arr_cur, out_csv)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="input csv")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    out_csv = args.out_csv

    do_parallel(indir, out_csv)


if __name__ == '__main__':
    try:
        logger.info("mpi_cnty_30m_npix_stats starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cnty_30m_npix_stats all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
