#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#




import argparse
import itertools
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.postprocess.core import deg_tiling_band
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def clip_by_blk_for_band(blk_id: str, base_indir, base_outdir, out_prefix, tiles, composite_rule, band, blk_shp,
                         with_overwrite=False, start_idx_suffix=1, with_simple_outdir=False):
    all_files = []
    suffix_list = []
    for tile in tiles:
        indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
        if not file_util.exists(indir):
            raise ValueError("indir (%s) not exists, the tile (%s) might not be processed, exiting..." % (indir, tile))
        # list files by band name, containing time-series images
        # N18E108.CF_1_Month.10m.2019.08.B12.tif
        band_suffix = "%s.tif" % band
        files = file_util.list_files(indir, band_suffix, recursive=False)
        if len(files) == 0:
            raise ValueError("no files found for tile (%s) by band suffix (%s) in dir (%s), skip." %
                             (tile, band_suffix, indir))
        all_files.append(files)

    all_band_files = list(itertools.chain.from_iterable(all_files))
    for bandfile in all_band_files:
        # S2.N18E108.CF_1_Month.10m.2019.08.B12.tif  # the new version of S2 10d.10m has the 'S2' prefix in filename
        # N18E108.Elevation.tif  # NASADEM
        filename = file_util.get_filename_in_path(bandfile)
        suffix = filename.split('.')[start_idx_suffix:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix_list.append(".".join(suffix))

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_band_files
    # group by suffix
    files_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    if with_simple_outdir:
        outdir = base_outdir
    else:
        outdir = "%s/%s/%s" % (base_outdir, blk_id, composite_rule)

    file_util.mkdir(outdir)
    success = True
    for key, value in files_dict.items():
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        # N18E108.Elevation.tif
        suffix = key
        files = value
        # outfile = "%s/%s.%s" % (outdir, blk_id, suffix)
        outfile = f"{outdir}/{out_prefix}{blk_id}.{suffix}"
        logger.info("all files cnt for blk_id (%s) and suffix (%s): %s, files: %s" % (blk_id, suffix, len(files), files))
        # clip is the same as deg_tiling
        success &= deg_tiling_band.do_tiling(files, blk_shp, outfile, with_average_fn=False,
                                             with_overwrite=with_overwrite)
        logger.info("done, blk_id (%s) and suffix (%s)" % (blk_id, suffix))
    return success


def _gen_tile_dict(incsv):
    df = pd.read_csv(incsv)
    id_dict = df.groupby('bk_id')['deg_tile'].apply(list).to_dict()
    return id_dict


def run_batch(blk_ids, base_indir, base_outdir, composite_rule, blk_id_dict, indir_shps, shp_prefix="",
              shp_suffix="", out_prefix="", with_overwrite=False, with_nbar=False, with_vi=False, with_dem=False,
              with_simple_outdir=False):
    cnt = len(blk_ids)
    i = 0
    sr_bands = const.S2_SR_LIST
    vi_bands = const.VI_BAND_LIST
    if with_nbar:
        logger.warning("NBAR is used, set SR/VI bands...")
        sr_bands = [f"{const.NBAR_PREFIX}{band}" for band in sr_bands]
        vi_bands = [f"{const.NBAR_PREFIX}{band}" for band in vi_bands]

    for blk_id in blk_ids:
        # blk_id = blk_id.upper()
        i += 1
        blk_shp = "%s/%s%s%s" % (indir_shps, shp_prefix, blk_id, shp_suffix)
        outdir = "%s/%s/%s" % (base_outdir, blk_id, composite_rule)
        # file_util.mkdir(outdir)
 
        if not file_util.exists(blk_shp):
            raise ValueError(f"blk shp does not exist: {blk_shp}")

        logger.info("rank: %s, %s/%s, blk: %s, shp: %s" % (rank, i, cnt, blk_id, blk_shp))
        tiles = blk_id_dict[blk_id]

        sucess = True
        logger.info("process SR bands...")
        for band in sr_bands:
            sucess &= clip_by_blk_for_band(blk_id, base_indir, base_outdir, out_prefix, tiles, composite_rule, band,
                                           blk_shp, with_overwrite, start_idx_suffix=2,
                                           with_simple_outdir=with_simple_outdir)

        if with_vi:
            logger.info("process VI bands...")
            for band in vi_bands:
                sucess &= clip_by_blk_for_band(blk_id, base_indir, base_outdir, out_prefix, tiles, composite_rule,
                                               band, blk_shp, with_overwrite, start_idx_suffix=2,
                                               with_simple_outdir=with_simple_outdir)

        if with_dem:
            logger.info("process dem bands...")
            for band in const.DEM_BAND_LIST:
                sucess &= clip_by_blk_for_band(blk_id, base_indir, base_outdir, out_prefix, tiles, composite_rule,
                                               band, blk_shp, with_overwrite, start_idx_suffix=1,
                                               with_simple_outdir=with_simple_outdir)
        # if sucess:
        #     file_util.touch_newest_flag(outdir, const.SUFFIX_CLIP_SUCCESS)


def do_parallel(csv_file, indir, outdir, composite_rule, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix,
                with_overwrite=False, with_nbar=False, with_vi=False, with_dem=False, with_simple_outdir=False):
    total_cnt = len(blk_ids)  # number of batches
    arr_blk_ids_cur = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, np.asarray(blk_ids))
    blk_id_dict = _gen_tile_dict(csv_file)
    run_batch(arr_blk_ids_cur, indir, outdir, composite_rule, blk_id_dict, indir_shps,
              shp_prefix, shp_suffix, out_prefix, with_overwrite, with_nbar, with_vi, with_dem, with_simple_outdir)


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of degree tiles and block ids")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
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
                        default="",
                        help="shp file prefix")
    parser.add_argument("-shp_suffix",
                        "--shp_suffix",
                        required=False,
                        default=".shp",
                        help="shp file suffix")
    parser.add_argument("-out_prefix",
                        "--out_prefix",
                        required=False,
                        default="",
                        help="output file prefix")
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")
    parser.add_argument("--with-vi",
                        dest="with_vi",
                        action='store_true',
                        help="whether to clip VI files, default is False")
    parser.add_argument("--with-dem",
                        dest="with_dem",
                        action='store_true',
                        help="whether to clip DEM files, default is False")
    parser.add_argument("--with_simple_outdir",
                        dest="with_simple_outdir",
                        action='store_true',
                        help="whether to clip DEM files, default is False")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    blk_ids = args.blk_ids
    rule = args.rule
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    with_vi = args.with_vi
    with_dem = args.with_dem
    indir_shps = args.indir_shps
    shp_suffix = args.shp_suffix
    shp_prefix = args.shp_prefix
    out_prefix = args.out_prefix
    with_simple_outdir = args.with_simple_outdir

    if rule is None:
        rule = ""

    do_parallel(csv_file, indir, outdir, rule, blk_ids, indir_shps, shp_prefix, shp_suffix, out_prefix,
                with_overwrite, with_nbar, with_vi, with_dem, with_simple_outdir)


if __name__ == '__main__':
    try:
        logger.info("mpi_clip_deg_by_blk_shp starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_clip_deg_by_blk_shp all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")    
    except Exception as e:
        logger.exception(e)
        exit(-1)
