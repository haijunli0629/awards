#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#


import argparse
import logging
import math
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5
from osgeo import gdal

from awards.common import const
from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.common.img import ImgSpace
from awards.s2.brdf import brdf_correct, c_factor
from awards.s2.brdf.c_factor import ANGLE_SCALE, SR_SCALE
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def _correct_in_batch(sat, img_info: ImgBasicInfo,
                      infile,
                      band,
                      sza_file, saa_file, vza_file, vaa_file,
                      batch_idx_in_rank,
                      batch_size_in_height,
                      batch_size_in_width,
                      n_batch, n_batch_height, n_batch_width, rank_cnt):
    width = img_info.width
    height = img_info.height

    dict_file_paths = {
        const.STR_SR: infile,
        const.ANGLE_SZA: sza_file,
        const.ANGLE_SAA: saa_file,
        const.ANGLE_VZA: vza_file,
        const.ANGLE_VAA: vaa_file
    }

    # only construct ImgSpace once in root
    if rank == ROOT:
        logger.info(f"rank {rank}/{rank_size}, ImgSpace ini with ImgBasicInfo...")
        img_space = ImgSpace(sat, dict_file_paths=dict_file_paths, info=img_info)
    else:
        img_space = None
    img_space = comm.bcast(img_space, root=ROOT)

    # 1. when we preprocess for SR without 'range_limit'/'cld_msk', we will copy the *.Harm.jp2 to tif directly,
    #    so the copied SR would be the same as *.jp2, in UInt16, nodata=const.Zero
    # 2. but the Angles files are Int16, nodata=const.Zero
    # that's why we cannot check dtype for BRDF correction, and here we cannot use the 'astype', which would
    # convert UInt16 to Int16 data in a wrong way
    df_dict = mpi_util.send_recv_img_space_x_arr(img_space, width, height,
                                                 batch_size_in_height, batch_size_in_width,
                                                 n_batch, n_batch_height, n_batch_width, rank_cnt,
                                                 with_invalid=False, tag_str="brdf", check_dtype=False, as_dtype=False)

    nodata = img_info.nodata
    if nodata is None:
        nodata = const.Int16_NoData
    res_val_tup_list = []
    i = 0
    cnt = len(batch_idx_in_rank)
    brdf_param = c_factor.BRDF_PARAMS[band]

    idx_nums = [idx.idx for idx in batch_idx_in_rank]
    logger.info(f"rank {rank}/{rank_size}, _correct_in_batch for idx: {idx_nums}")

    # a list of BatchIdx2D
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.debug("_correct_in_batch, rank: %s, %s/%s, xoff: %s, yoff: %s, "
                     "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                     (rank, i, cnt, xoff, yoff, xsize, ysize,
                      batch_size_in_width, batch_size_in_height))

        logger.debug(f"rank {rank}/{rank_size}, _correct_in_batch for idx {i}/{cnt}: {idx}")
        # get the array for current batch idx
        cur_df = df_dict[idx.idx]
        arr_in_int = cur_df[const.STR_SR].values  # the 'SR' column in df
        arr_mask = (arr_in_int != nodata).astype(np.uint8)

        arr_in = arr_in_int / SR_SCALE  # scale to 0-1 for calculation
        arr_sza = cur_df[const.ANGLE_SZA].values / ANGLE_SCALE
        arr_saa = cur_df[const.ANGLE_SAA].values / ANGLE_SCALE
        arr_vza = cur_df[const.ANGLE_VZA].values / ANGLE_SCALE
        arr_vaa = cur_df[const.ANGLE_VAA].values / ANGLE_SCALE
        arr_nbar = brdf_correct.core_calculation(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                                                 nodata=const.Int16_NoData)
        # we don't limit the range in 0-10000, which should depend on user's choice
        # for example, when apply cloud mask to NBAR, we will apply the range limit
        # arr_nbar[arr_nbar > SR_SCALE] = SR_SCALE    # upper limit as 10,000
        tmp_val_2d = np.reshape(arr_nbar, (ysize, xsize))
        res_val_tup_list.append((idx.idx, xoff, yoff, tmp_val_2d))

    return res_val_tup_list


def do(sat, infile, band, sza_file, saa_file, vza_file, vaa_file, outfile, batch_size_in_height, batch_size_in_width,
       with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return

    # only read infile once in root
    if rank == ROOT:
        img_info = ImgBasicInfo(infile)
    else:
        img_info = None

    img_info = comm.bcast(img_info, root=ROOT)
    logger.debug("do brdf correction for infile: %s" % infile)

    # ==================== read basic info, prepare for mpi running
    if batch_size_in_height is None:
        batch_size_in_height = img_info.height
    if batch_size_in_width is None:
        batch_size_in_width = img_info.width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(img_info.height / batch_size_in_height)
    n_batch_width = math.ceil(img_info.width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    # ============== prediction with standard error, mpi running ==========
    val_tup_list = _correct_in_batch(sat, img_info, infile, band,
                                     sza_file, saa_file, vza_file, vaa_file,
                                     batch_idx_in_rank, batch_size_in_height, batch_size_in_width,
                                     n_batch, n_batch_height, n_batch_width, rank_size)

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, val_tup_list)
    mpi_util.gather_and_write(send_obj, ROOT, outfile, height=img_info.height, width=img_info.width,
                              geos=img_info.geos, proj=img_info.proj,
                              gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)


def main():
    parser = argparse.ArgumentParser(description="MPI: correct BRDF effects by c-factor")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input band file to correct")
    parser.add_argument("-b",
                        "--band",
                        required=True,
                        help="band name, eg: B02")
    parser.add_argument("-sza",
                        "--sza_file",
                        required=True,
                        help="solar zenith angle band")
    parser.add_argument("-saa",
                        "--saa_file",
                        required=True,
                        help="solar azimuth angle band")
    parser.add_argument("-vza",
                        "--vza_file",
                        required=True,
                        help="view zenith angle band")
    parser.add_argument("-vaa",
                        "--vaa_file",
                        required=True,
                        help="view azimuth angle band")
    parser.add_argument("-o",
                        "--outfile",
                        help="output file")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sat",
                        "--satellite",
                        required=False,
                        help="satellite options [S2, L8, HLS], default: S2")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    band = args.band
    sza_file = args.sza_file
    saa_file = args.saa_file
    vza_file = args.vza_file
    vaa_file = args.vaa_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    sat = args.satellite

    if sat is None:
        sat = Satellite.S2
    elif isinstance(sat, str):
        sat = Satellite[sat]

    do(sat, infile, band, sza_file, saa_file,
       vza_file, vaa_file, outfile, batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_brdf_correct starting...")
        begin_time = datetime.now()
        main()
        logger.info("mpi_brdf_correct all done, running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
