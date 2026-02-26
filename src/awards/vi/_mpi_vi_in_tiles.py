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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.util import mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def get_current_tiles_in_rank(tiles):
    total_cnt = len(tiles)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_tiles = np.array(tiles)[batch_idx_in_rank]
    return cur_tiles


def add_parser():
    parser = argparse.ArgumentParser(description="MPI - cal VI in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for degree tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-t",
                        "--tiles",
                        nargs='+',
                        required=True,
                        help="degree tile names, for example: n46e126")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-y',
                        '--year',
                        help="year of composite, default is 2019",
                        required=False)
    parser.add_argument('-n',
                        '--nth_of_frequencies',
                        nargs='+',
                        type=int,
                        help="the nth list of frequency to composite, if not provided, we'll composite for all "
                             "intervals calculated from frequency",
                        required=False)
    args_util.add_arg_for_overwrite(parser)

    return parser
