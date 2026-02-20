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
from datetime import datetime

import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import geo_proj_match
from awards.common import const
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(df: pd.DataFrame, base_indir, base_outdir, ref_indir, composite_rule, ref_suffix, resolution):
    cnt = len(df)
    i = 0
    for index, row in df.iterrows():
        i += 1
        target = row['target']
        tile = row['tile']
        block = row['block']

        if not target:
            logger.warning("rank: %s, %s/%s, tile (%s) not a target, skip." % (rank, i, cnt, tile))
            continue

        indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
        ref_tif = "%s/%s%s" % (ref_indir, block, ref_suffix)
        if not file_util.exists(indir):
            logger.error("rank: %s, %s/%s, indir not exists: %s, skip." % (rank, i, cnt, indir))
            continue
        if not file_util.exists(ref_tif):
            logger.warning("rank: %s, %s/%s, ref_tif not exists: %s, skip." % (rank, i, cnt, ref_tif))
            continue

        logger.info("rank: %s, %s/%s, indir: %s, ref: %s" % (rank, i, cnt, indir, ref_tif))

        outdir = "%s/%s/%s" % (base_outdir, tile, composite_rule)
        file_util.mkdir(outdir)

        files = []
        for band in const.S2_SR_LIST:
            band_files = file_util.list_files(indir, "%s.tif" % band, recursive=False)
            files.append(band_files)

        all_files = list(itertools.chain.from_iterable(files))
        for file in all_files:
            infile = file
            filename = file_util.get_filename_in_path(infile)
            outfile = "%s/%s" % (outdir, filename)
            geo_proj_match.do(infile, ref_tif, resolution, outfile)


def do_parallel(csv, base_indir, base_outdir, ref_indir, composite_rule, ref_suffix, resolution):
    df = pd.read_csv(csv)
    df = df[df['target'] == 1]  # only process when target is 1
    total_cnt = len(df)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank)
    df_cur = df.loc[batch_idx_in_rank]
    run_batch(df_cur, base_indir, base_outdir, ref_indir, composite_rule, ref_suffix, resolution)


def main():
    parser = argparse.ArgumentParser(description="MPI - conver to geographic project to match reference tif")
    parser.add_argument("-csv",
                        "--csv_file",
                        required=True,
                        help="csv file which contains the pair of S2 tiles and block IDs")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-r",
                        "--resolution",
                        type=float,
                        required=True,
                        help="resampling resolution (nearest method)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-irefs",
                        "--indir_refs",
                        required=True,
                        help="base input dir for reference tif files used to match the extent")
    parser.add_argument("-ref_suffix",
                        "--ref_suffix",
                        required=True,
                        help="reference tif file suffix")
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    csv_file = args.csv_file
    indir = args.indir
    outdir = args.outdir
    indir_refs = args.indir_refs
    rule = args.rule
    ref_suffix = args.ref_suffix
    resolution = args.resolution

    if rule is None:
        rule = "1m.10m"

    do_parallel(csv_file, indir, outdir, indir_refs, rule, ref_suffix, resolution)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_geo_proj_match starting...")
        main()

        logger.info("mpi_geo_proj_match all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")    
    except Exception as e:
        logger.exception(e)
        exit(-1)
