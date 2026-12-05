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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import yml_logging
from awards.ml.agg import mpi_aggregate
from awards.util import args_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    parser.add_argument("-c",
                        "--conf_yml",
                        required=True,
                        help="yaml config file which defines input and output classes and files")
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
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    conf = args.conf_yml
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite

    mpi_aggregate.do(conf, batch_size_in_height=batch_size_in_height, batch_size_in_width=batch_size_in_width, 
                     with_overwrite=with_overwrite)

if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("start...")

        main()

        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort(1)
        exit(-1)
