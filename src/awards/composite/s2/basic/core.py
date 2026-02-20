#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging

from awards.common import const
from awards.util import args_util

logger = logging.getLogger(__name__)


def add_args_parser():
    parser = argparse.ArgumentParser(description="count observation composite")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-vi',
                        '--vi_band',
                        required=False,
                        help='vi band used for median composite')
    parser.add_argument('-nd',
                        '--nodata_list',
                        nargs='+',
                        type=int,
                        help='nodata_list',
                        required=False)
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-nth_start',
                        '--nth_of_start',
                        type=int,
                        help="the nth to to start for composite",
                        required=False)
    parser.add_argument('-nth_end',
                        '--nth_of_end',
                        type=int,
                        help="the nth to to start for composite",
                        required=False)
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output directory")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    parser.add_argument("--with-invalid",
                        dest="with_invalid",
                        action='store_true',
                        help="whether to tolerate invalid tif when make the composite, default is False")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)
    return parser

