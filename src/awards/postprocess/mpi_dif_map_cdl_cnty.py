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

import numpy as np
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


def do_parallel(indir_map, indir_cdl, out_csv, with_overwrite=False):
    all_files = file_util.list_files_of(indir_cdl, prefix="", suffix=".tif", recursive=False)
    cntys = []
    for f in all_files:
        # us_20001.30m.cdl.tif
        filename = file_util.get_filename_in_path(f)
        cnty = filename.split('.')[0]
        cntys.append(cnty)

    total_cnt = len(cntys)  # number of batches
    cur_cntys = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, cntys)
    run_batch(total_cnt, indir_map, indir_cdl, cur_cntys, out_csv, with_overwrite)


def run_batch(total_cnt, indir_map, indir_cdl, cntys, out_csv, with_overwrite=False):
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning("out_csv (%s) exists, skipping..." % out_csv)
        return

    cnt = len(cntys)
    tmp_out_csv_list = []
    for i, cnty in enumerate(cntys, start=1):
        logger.info("rank: %s/%s, %s/%s, extract tile: %s" % (rank, rank_size, i, cnt, cnty))
        map = f"{indir_map}/{cnty}.30m.cat.bin.tif"  # us_20001.30m.cat.bin.tif
        cdl = f"{indir_cdl}/{cnty}.30m.cdl.tif"  # us_20001.30m.cdl.tif
        df = pd.DataFrame()
        df['map'] = gdal_func.readFile2Arr1d(map)
        df['cdl'] = gdal_func.readFile2Arr1d(cdl)

        map_corn = (df["map"] == 1).sum()
        cdl_corn = (df["cdl"] == 1).sum()

        map_soy = (df["map"] == 2).sum()
        cdl_soy = (df["cdl"] == 2).sum()

        rel_diff_corn = np.nan
        rel_diff_soy = np.nan

        if cdl_corn > 0:
            rel_diff_corn = (map_corn - cdl_corn) / cdl_corn

        if cdl_soy > 0:
            rel_diff_soy = (map_soy - cdl_soy) / cdl_soy

        out_df = pd.DataFrame([{
            "cnty": cnty,
            "rel_diff_corn": rel_diff_corn,
            "rel_diff_soy": rel_diff_soy,
            "map_corn_cnt": int(map_corn),
            "cdl_corn_cnt": int(cdl_corn),
            "map_soy_cnt": int(map_soy),
            "cdl_soy_cnt": int(cdl_soy),
        }])

        dirname, basename = os.path.split(out_csv)
        file_util.mkdir(dirname)
        tmp_out_csv = tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                                  suffix=const.SUFFIX_CSVTMP, dir=dirname).name
        out_df.to_csv(tmp_out_csv, index=False, header=True, sep=',', float_format='%.6f')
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
    parser.add_argument("-indir_map",
                        "--indir_map",
                        required=True,
                        help="input dir")
    parser.add_argument("-indir_cdl",
                        "--indir_cdl",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_map = args.indir_map
    indir_cdl = args.indir_cdl
    out_csv = args.out_csv
    with_overwrite = args.with_overwrite

    do_parallel(indir_map, indir_cdl, out_csv, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_dif_map_cdl_cnty starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_dif_map_cdl_cnty all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)
