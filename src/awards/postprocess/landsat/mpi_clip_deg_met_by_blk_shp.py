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

from awards.postprocess.core import deg_tiling_band
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def clip_by_blk_for_band(blk_id: str, base_indir, base_outdir, out_prefix, tiles, band, blk_shp, with_overwrite=False):
    all_files = []
    suffix_list = []
    for tile in tiles:
        indir = "%s/%s" % (base_indir, tile)
        if not file_util.exists(indir):
            raise ValueError("indir (%s) not exists, the tile (%s) might not be processed, exiting..." % (indir, tile))
        met_file = f"{indir}/{band}.tif"
        if not file_util.exists(met_file):
            raise ValueError("no files found for tile (%s) by band (%s) in dir (%s)!" % (tile, band, indir))
        all_files.append(met_file)

    for bandfile in all_files:
        # green_sd.tif
        filename = file_util.get_filename_in_path(bandfile)
        suffix_list.append(filename)

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_files
    # group by suffix
    files_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    outdir = "%s/%s" % (base_outdir, blk_id)
    file_util.mkdir(outdir)
    success = True
    cnt = len(files_dict.items())
    i = 0
    for key, value in files_dict.items():
        i += 1
        suffix = key
        files = value
        # outfile = f"{outdir}/{out_prefix}{blk_id}.{suffix}"
        if out_prefix is None:
            outfile = f"{outdir}/{suffix}"
        else:
            outfile = f"{outdir}/{out_prefix}{suffix}"
        logger.info(f"{i}/{cnt}: all files cnt for blk_id ({blk_id}) and suffix ({suffix}): {len(files)}")
        # clip is the same as deg_tiling
        success &= deg_tiling_band.do_tiling(files, blk_shp, outfile, with_average_fn=False,
                                             with_overwrite=with_overwrite)
        logger.info(f"{i}/{cnt}: done, blk_id ({blk_id}) and suffix ({suffix})")
    return success


def _gen_tile_dict(incsv):
    df = pd.read_csv(incsv)
    id_dict = df.groupby('bk_id')['deg_tile'].apply(list).to_dict()
    return id_dict


def run_batch(blk_ids, base_indir, met_conf, base_outdir, blk_id_dict, indir_shps, shp_prefix="",
              shp_suffix="", out_prefix="", with_overwrite=False):
    cnt = len(blk_ids)
    i = 0
    met_bands = file_util.read_lines(met_conf)
    for blk_id in blk_ids:
        blk_id = blk_id.upper()
        i += 1
        blk_shp = "%s/%s%s%s" % (indir_shps, shp_prefix, blk_id, shp_suffix)
        outdir = "%s/%s" % (base_outdir, blk_id)
        file_util.mkdir(outdir)
 
        if not file_util.exists(blk_shp):
            raise ValueError(f"blk shp does not exist: {blk_shp}")

        logger.info("rank: %s, %s/%s, blk: %s, shp: %s" % (rank, i, cnt, blk_id, blk_shp))
        tiles = blk_id_dict[blk_id]

        sucess = True
        logger.info("process SR bands...")
        i = 0
        cnt = len(met_bands)
        for band in met_bands:
            i += 1
            logger.info(f"{i}/{cnt}: {band}")
            sucess &= clip_by_blk_for_band(blk_id, base_indir, base_outdir, out_prefix, tiles, band,
                                           blk_shp, with_overwrite)


def do_parallel(csv_file, indir, met_conf, outdir, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix,
                with_overwrite=False):
    total_cnt = len(blk_ids)  # number of batches
    arr_blk_ids_cur = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, np.asarray(blk_ids))
    blk_id_dict = _gen_tile_dict(csv_file)
    run_batch(arr_blk_ids_cur, indir, met_conf, outdir, blk_id_dict, indir_shps,
              shp_prefix, shp_suffix, out_prefix, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip tif files by blk shp")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and block ids")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-c",
                        "--met_conf",
                        required=True,
                        help="config file containing all the metrics bands")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-blk_ids",
                        "--blk_ids",
                        nargs='+',
                        required=True,
                        help="degree tile names, for example: n46e126")
    parser.add_argument("-ishps",
                        "--indir_shps",
                        required=True,
                        help="base input dir for block shapefiles used to clip tif")
    parser.add_argument("-shp_prefix",
                        "--shp_prefix",
                        required=False,
                        default=None,
                        help="shp file prefix")
    parser.add_argument("-shp_suffix",
                        "--shp_suffix",
                        required=True,
                        help="shp file suffix")
    parser.add_argument("-out_prefix",
                        "--out_prefix",
                        required=False,
                        default="",
                        help="output file prefix")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    met_conf = args.met_conf
    blk_ids = args.blk_ids
    with_overwrite = args.with_overwrite
    indir_shps = args.indir_shps
    shp_suffix = args.shp_suffix
    shp_prefix = args.shp_prefix
    out_prefix = args.out_prefix

    do_parallel(csv_file, indir, met_conf, outdir, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix,
                with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_deg_met_by_blk_shp starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_clip_deg_met_by_blk_shp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")    
    except Exception as e:
        logger.exception(e)
        exit(-1)
