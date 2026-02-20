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
from osgeo import gdal

from awards.agg.core import aggregate
from awards.agg.core.aggregate import COL_MASK, COL_PROB, COL_PROB_SE
from awards.agg.core.param import AggParameters
from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(conf, with_overwrite=False):
    params = AggParameters(conf)
    agg_class = params.aggregate_class

    if not with_overwrite:
        # if file_util.exists(agg_class.pred_file) \
        if file_util.exists(agg_class.prob_file) \
                and file_util.exists(agg_class.prob_se_file) \
                and file_util.exists(agg_class.mask_file):
            logger.warning("all outfile exist, skip., agg_class: %s" % agg_class)
            return

    info = ImgBasicInfo(params.reference_tif)
    width = info.width
    height = info.height
    geos = info.geos
    proj = info.proj
    gdal_dtype = gdal.GDT_Byte
    nodata = const.UInt8_NoData

    xsize = width
    ysize = height

    input_data = aggregate.read_input_data(params, xsize=xsize, ysize=ysize)
    tmp_df_agg = aggregate.aggregate_with_chunk(input_data)

    out_agg = params.aggregate_class

    tmp_mask_2d = np.reshape(tmp_df_agg[COL_MASK].values, (ysize, xsize))
    write(tmp_mask_2d, out_agg.mask_file, geos=geos, proj=proj, gdal_dtype=gdal_dtype, nodata=nodata)

    # scale prob and se to UInt16 by 1000 for probability threshold statistics with 0.001 interval
    scale = 1000
    tmp_prob = (tmp_df_agg[COL_PROB].values * scale).round(0).astype(np.uint16)
    tmp_prob_2d = np.reshape(tmp_prob, (ysize, xsize))
    write(tmp_prob_2d, out_agg.prob_file, geos=geos, proj=proj, gdal_dtype=gdal.GDT_UInt16, nodata=const.UInt16_NoData)

    tmp_prob_se = (tmp_df_agg[COL_PROB_SE].values * scale).round(0).astype(np.uint16)
    tmp_prob_se_2d = np.reshape(tmp_prob_se, (ysize, xsize))
    write(tmp_prob_se_2d, out_agg.prob_se_file, geos=geos, proj=proj, gdal_dtype=gdal.GDT_UInt16, nodata=const.UInt16_NoData)


def write(arr2d, out_tif, geos, proj, gdal_dtype=None, nodata=const.Zero):
    file_util.mkdir_for_file(out_tif)
    logger.info(f"writeArr2Tif: {out_tif}")
    gdal_func.writeArr2Tif(out_tif, arr2d, bandIndex=1, noData=nodata, gdal_dtype=gdal_dtype, geos=geos, proj=proj)


def run_batch(confs, with_overwrite=False):
    i = 1
    cnt = len(confs)
    for conf in confs:
        logger.info(f"{i}/{cnt}, conf: {conf}")
        do(conf, with_overwrite)
        i += 1


def do_parallel(conf_yml_dir, with_overwrite=False):
    files = file_util.list_files(conf_yml_dir, suffix="yaml", recursive=False)
    total_cnt = len(files)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_files = np.array(files)[batch_idx_in_rank]
    run_batch(cur_files, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    parser.add_argument("-conf_yml_dir",
                        "--conf_yml_dir",
                        required=True,
                        help="yaml config file which defines input and output classes and files")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    conf_yml_dir = args.conf_yml_dir
    with_overwrite = args.with_overwrite

    do_parallel(conf_yml_dir, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_aggregate start...")
        main()
        logger.info("mpi_aggregate done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
