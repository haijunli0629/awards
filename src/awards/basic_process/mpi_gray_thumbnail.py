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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const, gdal_func
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))
SUFFIX = ".tif"


def do_parallel(indir, in_suffix, outdir, srcNodata, vrtNodata, with_overwrite=False, recursive=False,
                widthPct=50, heightPct=50):
    files = file_util.list_files(indir, in_suffix, recursive)
    total_cnt = len(files)  # number of batches
    cur_files = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, files)
    # run_batch(cur_files, outdir, with_overwrite=with_overwrite)

    cnt = len(cur_files)
    i = 0
    for file in cur_files:
        i += 1
        logger.info("rank: %s/%s, %s/%s, tile: %s" % (rank, rank_size, i, cnt, file))
        filename = file_util.get_filename_in_path(file)
        outfile = outdir + "/" + filename.replace(".tif", ".thumb.jpg")
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("outfile exist, skipping: %s" % outfile)
            continue
        gdal_func.gen_gray_thumb(file, outfile, with_overwrite=with_overwrite, srcNodata=srcNodata,
                                 vrtNodata=vrtNodata, widthPct=widthPct, heightPct=heightPct)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        help="input prob tif suffix, default: .tif")
    parser.add_argument("-o",
                        "--outdir",
                        required=False,
                        help="outdir of thumbnails, default: $indir")
    parser.add_argument("-srcNodata",
                        "--srcNodata",
                        required=False,
                        default=const.Zero,
                        help="srcNodata")
    parser.add_argument("-vrtNodata",
                        "--vrtNodata",
                        required=False,
                        default=const.Zero,
                        help="vrtNodata")
    parser.add_argument("-widthPct",
                        "--widthPct",
                        required=False,
                        default=50,
                        help="widthPct")
    parser.add_argument("-heightPct",
                        "--heightPct",
                        required=False,
                        default=50,
                        help="heightPct")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_recursive(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix = args.suffix
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    with_recursive = args.with_recursive
    srcNodata = args.srcNodata
    vrtNodata = args.vrtNodata
    widthPct = args.widthPct
    heightPct = args.heightPct

    if outdir is None:
        outdir = indir
    if suffix is None:
        suffix = SUFFIX

    do_parallel(indir, suffix, outdir, srcNodata, vrtNodata, with_overwrite, with_recursive,
                widthPct=widthPct, heightPct=heightPct)


if __name__ == '__main__':
    try:
        logger.info("mpi_gray_thumbnail starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_gray_thumbnail all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
