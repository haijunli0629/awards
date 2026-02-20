#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/03/08 10:00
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
from awards.util import ard_util, args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

BAND_DICT = {
    1: "blue",
    2: "green",
    3: "red",
    4: "nir",
    5: "swir1",
    6: "swir2",
    7: "t1",
    8: "qa",
}

SCALE = 10000

TGT_VALS = [1, 2]


def _stat_blk(blk_id, blk_tgt_file, blk_ard_dir, outdir, year, ard_prefix="", ard_suffix=".tif", with_overwrite=False):
    ard_intvs = ard_util.get_16d_ints(year)
    arr_tgt = gdal_func.readFile2Arr1d(blk_tgt_file)

    logger.info(f"{rank}/{rank_size}, year: {year}, ard_intvs: {ard_intvs}")

    logger.info("ndvi...")
    band_name = "ndvi"
    out_csv = f"{outdir}/{band_name}/{blk_id}.{year}.{band_name}.csv"
    file_util.mkdir_for_file(out_csv)
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"out_csv exist: {out_csv}, skip...")
        return

    df_ndvi = pd.DataFrame()
    df_ndvi['tgt'] = arr_tgt
    df_ndvi['band'] = band_name
    df_ndvi['year'] = year
    df_ndvi['blk'] = blk_id
    for intv in ard_intvs:
        ard_file = f"{blk_ard_dir}/{blk_id}/{ard_prefix}{intv}{ard_suffix}"
        if not file_util.exists(ard_file):
            raise ValueError(f"ard file not exists: {ard_file}")
        logger.info(f"{rank}/{rank_size}, reading ard intv: {ard_file}")
        tmp_df = pd.DataFrame()
        tmp_df['red'] = gdal_func.readFile2Arr1d(ard_file, 3)
        tmp_df['nir'] = gdal_func.readFile2Arr1d(ard_file, 4)
        tmp_df['ndvi'] = (tmp_df['nir'] - tmp_df['red']) / (tmp_df['nir'] + tmp_df['red'])
        df_ndvi[str(intv)] = tmp_df['ndvi'] * SCALE

    df_ndvi = df_ndvi[df_ndvi['tgt'].isin(TGT_VALS)]
    df_ndvi.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.0f')
    logger.info(f"{rank}/{rank_size}, saved: {out_csv}")


def run_batch(indir_tgt, indir_ard, year, blk_ids, outdir, tgt_prefix="", tgt_suffix=".tif", with_overwrite=False):
    for blk_id in blk_ids:
        # /gpfs/glad1/Haijun/data/CDL/2008_30m_cdls/corn.soy.blk.2018/2018_H_10.cdl.30m.tif
        blk_tgt_file = f"{indir_tgt}/{tgt_prefix}{blk_id}{tgt_suffix}"
        _stat_blk(blk_id, blk_tgt_file, indir_ard, outdir, year, ard_prefix=f"{blk_id}.", with_overwrite=with_overwrite)


def do_parallel(indir_tgt, indir_ard, year, blk_ids, outdir, tgt_prefix, tgt_suffix, with_overwrite):
    total_cnt = len(blk_ids)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    arr_cur = np.asarray(blk_ids)[batch_idx_in_rank]
    run_batch(indir_tgt, indir_ard, year, arr_cur, outdir, tgt_prefix, tgt_suffix, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-indir_tgt",
                        "--indir_tgt",
                        required=True,
                        help="input dir of target files, e.g., corn/soy crop mask in blocks")
    parser.add_argument("-indir_ard",
                        "--indir_ard",
                        required=True,
                        help="input dir of landsat ard")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="specific year for ard")
    parser.add_argument("-tgt_prefix",
                        "--tgt_prefix",
                        required=False,
                        default="",
                        help="target file prefix")
    parser.add_argument("-tgt_suffix",
                        "--tgt_suffix",
                        required=False,
                        default="",
                        help="target file suffix")
    parser.add_argument("-blk_ids",
                        "--blk_ids",
                        nargs='+',
                        required=True,
                        help="blk ids, for example: H_01")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_tgt = args.indir_tgt
    indir_ard = args.indir_ard
    outdir = args.outdir
    year = args.year
    blk_ids = args.blk_ids
    tgt_prefix = args.tgt_prefix
    tgt_suffix = args.tgt_suffix
    with_overwrite = args.with_overwrite

    do_parallel(indir_tgt, indir_ard, year, blk_ids, outdir, tgt_prefix, tgt_suffix, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_stat_blk_ndvi_with_tgt starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_stat_blk_ndvi_with_tgt all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        exit(-1)
