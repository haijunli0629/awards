#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#




import argparse
import logging
import math
import sys
from datetime import datetime

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import readDs2Arr
from awards.postprocess import mpi_cal_prob_area_chunk_with_mask
from awards.postprocess.core.cal_prob_area_in_tile import COL_SUM, PROB_LIMIT, RESOLUTION
from awards.postprocess.core.cal_prob_area_with_clz_bnd_stra_masks_in_tile import (
    COLS_GROUP_CLZ_BND_STRA,
    cal_area_in_2d_arr_with_clz_bnd_stra_masks,
)
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(infile, clz_mask, bnd_mask, stra_mask, out_csv, prob_limit=None,
       batch_size_in_height=None,
       batch_size_in_width=None,
       with_overwrite=False,
       resolution=None,
       nodata_set=None):
    if resolution is None:
        resolution = RESOLUTION
    if prob_limit is None:
        prob_limit = PROB_LIMIT
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning("out_csv (%s) exists, skipping..." % out_csv)
        return

    ds = gdal.Open(infile)
    width = ds.RasterXSize
    height = ds.RasterYSize

    ds_clz_mask = gdal.Open(clz_mask)
    width_clz_mask = ds_clz_mask.RasterXSize
    height_clz_mask = ds_clz_mask.RasterYSize

    ds_bnd_mask = gdal.Open(bnd_mask)
    width_bnd_mask = ds_bnd_mask.RasterXSize
    height_bnd_mask = ds_bnd_mask.RasterYSize

    ds_stra_mask = gdal.Open(stra_mask)
    width_stra_mask = ds_stra_mask.RasterXSize
    height_stra_mask = ds_stra_mask.RasterYSize

    if width != width_clz_mask or height != height_clz_mask \
            or width != width_bnd_mask or height != height_bnd_mask \
            or width != width_stra_mask or height != height_stra_mask:
        raise ValueError("infile (%s, %s) and clz_mask (%s, %s) or bnd_mask (%s, %s), or stra_mask (%s, %s) "
                         "have different width/height!" %
                         (width, height, width_clz_mask, height_clz_mask,
                          width_bnd_mask, height_bnd_mask, width_stra_mask, height_stra_mask))

    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    all_prob_set = set(range(0, prob_limit + 1))
    ulx, lry, lrx, uly = gdal_func.get_extent_coordinates_by_ds(ds)
    df_out = _batch_calculate(ds, ds_clz_mask, ds_bnd_mask, ds_stra_mask,
                              batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                              all_prob_set, ulx, uly, resolution, nodata_set)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, df_out)
    mpi_cal_prob_area_chunk_with_mask.gather_and_write(send_obj, ROOT, out_csv, cols_group=COLS_GROUP_CLZ_BND_STRA)


def _batch_calculate(ds, ds_clz_mask, ds_bnd_mask, ds_stra_mask,
                     batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                     all_prob_set, ulx, uly, resolution, nodata_set=None):
    logger.info("_batch_calculate starting, rank: %s, idx_in_rank: %s" % (rank, batch_idx_in_rank))
    width = ds.RasterXSize
    height = ds.RasterYSize
    # ulx, lry, lrx, uly = gdal_func.get_extent_coordinates_by_ds(dataset)
    i = 0
    cnt = len(batch_idx_in_rank)
    list_df = []
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_batch_calculate, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))
        arr2d = readDs2Arr(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        arr2d_clz_mask = readDs2Arr(ds_clz_mask, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        arr2d_bnd_mask = readDs2Arr(ds_bnd_mask, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        arr2d_stra_mask = readDs2Arr(ds_stra_mask, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)

        logger.info("rank: %s, %s/%s, cal_area_in_2d_arr_with_mask, ulx: %s, uly: %s, yoff: %s, resolution: %s"
                    % (rank, i, cnt, ulx, uly, yoff, resolution))
        tmp_df_area = cal_area_in_2d_arr_with_clz_bnd_stra_masks(arr2d, arr2d_clz_mask, arr2d_bnd_mask, arr2d_stra_mask,
                                                                 all_prob_set, ulx, uly, yoff, resolution, nodata_set)
        list_df.append(tmp_df_area)

    # merge dataframes and summarize column values
    df_area = pd.concat(list_df).groupby(COLS_GROUP_CLZ_BND_STRA).sum().reset_index()
    arr_area_sum = df_area.sum(axis=1).values
    df_area[COL_SUM] = arr_area_sum
    return df_area


def main():
    parser = argparse.ArgumentParser(description="MPI: calculate pixel areas by probability for one input file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-clz_msk",
                        "--class_mask",
                        required=True,
                        help="input file of class mask")
    parser.add_argument("-bnd_msk",
                        "--boundary_mask",
                        required=True,
                        help="input file of class mask")
    parser.add_argument("-stra_msk",
                        "--stratum_mask",
                        required=True,
                        help="input file of stratum mask")
    parser.add_argument("-o",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    parser.add_argument("-l",
                        "--prob_limit",
                        type=int,
                        required=False,
                        help="probability limit, default: 100 (for Byte values [0, 100])")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height, a MPI process for each batch")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    parser.add_argument("-n",
                        "--no_data_list",
                        type=int,
                        nargs='+',
                        required=False,
                        help="batch size in image height, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=False,
                        help="pixel resolution in degree, default: 0.0001 degree (roughly 10 m)")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    class_mask = args.class_mask
    boundary_mask = args.boundary_mask
    stratum_mask = args.stratum_mask
    out_csv = args.out_csv
    prob_limit = args.prob_limit
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    no_data_list = args.no_data_list
    with_overwrite = args.with_overwrite
    resolution = args.resolution

    if no_data_list is not None:
        no_data_set = set(no_data_list)
    else:
        no_data_set = set(const.UInt8_NoData)
    do(infile, class_mask, boundary_mask, stratum_mask, out_csv, prob_limit, batch_size_in_height, batch_size_in_width,
       with_overwrite, resolution, no_data_set)


if __name__ == '__main__':
    """ Usage: calculate area statistics for pixels within a boundary mask (for example, state/province boundaries), 
        a class mask (aggregated crop type mask) and a stratum mask (Low/Medium/High) from the probability layer;
        1. the output will be a csv file containing rows of area statistics for all probabilities in all boundary 
            masks (state/province/county etc.) for all crop types:
            ----------------------------------------------------------------------
            boundary.mask      |    class.mask         |  stratum.mask | 0  | 1  | ... | 100 | sum
            TX (digital code)  | maize (digital code)  |   1           | xx | xx | ... | xx  | xx
            TX (digital code)  |   soy (digital code)  |   2           | xx | xx | ... | xx  | xx
            KS (digital code)  | maize (digital code)  |   3           | xx | xx | ... | xx  | xx
            KS (digital code)  |   soy (digital code)  |   1           | xx | xx | ... | xx  | xx
    """
    try:
        logger.info("mpi_cal_prob_area_chunk_with_clz_bnd_stra_masks starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_cal_prob_area_chunk_with_clz_bnd_stra_masks all done. running_time: %s"
                    % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")

    except Exception as e:
        logger.exception(e)
        exit(-1)
