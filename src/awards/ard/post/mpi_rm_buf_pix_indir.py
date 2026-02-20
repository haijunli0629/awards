#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import argparse
import logging
import sys
from datetime import datetime

from ard.post import rm_buf_pix
from mpi4py import MPI

from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = "prob.10m.tif"


def run_batch(infiles, outdir, with_round_bnd=False, with_overwrite=False):
    cnt = len(infiles)
    i = 1
    for infile in infiles:
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"
        logger.info(f"{i}/{cnt}, infile: {infile}, outfile: {outfile}")
        rm_buf_pix.do(infile, outfile, with_overwrite, with_round_bnd)
        i += 1


def do_parallel(indir, met_conf, outdir, with_round_bnd, with_overwrite=False):
    if met_conf is None:
        infiles = file_util.list_files(indir, suffix=".tif", recursive=False)
        total_cnt = len(infiles)  # number of batches
        cur_files = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, infiles)
        run_batch(cur_files, outdir, with_round_bnd, with_overwrite)
    else:
        met_bands = file_util.read_lines(met_conf)
        infiles = []
        for met in met_bands:
            infile = f"{indir}/{met}.tif"
            infiles.append(infile)
        total_cnt = len(infiles)  # number of batches
        cur_files = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, infiles)
        run_batch(cur_files, outdir, with_round_bnd, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="remove bufferred 2 pixel, 4004x4004 -> 4000x4000")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-c",
                        "--met_conf",
                        required=False,
                        default=None,
                        help="config file containing all the metrics bands")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("--with-round-bnd",
                        dest="with_round_bnd",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    met_conf = args.met_conf
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    with_round_bnd = args.with_round_bnd

    do_parallel(indir, met_conf, outdir, with_round_bnd, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("mpi_rm_buf_pix_indir starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_rm_buf_pix_indir all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
