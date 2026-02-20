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

from awards.agg.core import aggregate
from awards.agg.core.param import AggParameters
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def do(conf, with_overwrite=False):
    params = AggParameters(conf)
    agg_class = params.aggregate_class

    if not with_overwrite:
        if file_util.exists(agg_class.prob_file) \
                and file_util.exists(agg_class.prob_se_file) \
                and file_util.exists(agg_class.mask_file):
            logger.warning("all outfile exist, skip., agg_class: %s" % agg_class)
            return

    info = ImgBasicInfo(params.reference_tif)
    width = info.width
    height = info.height

    logger.info("read_input_data...")
    input_data = aggregate.read_input_data(params, xsize=width, ysize=height, with_mask=True)

    logger.info("agg_from_mask...")
    df_agg = aggregate.agg_from_mask(input_data)

    ref_file = params.reference_tif
    img_info = ImgBasicInfo(ref_file)
    logger.info("write agg output...")
    aggregate.write_agg_output(ref_file, agg_class, df_agg, img_info.height, img_info.width)


def main():
    parser = argparse.ArgumentParser(description="MPI: agg binary class")
    parser.add_argument("-c",
                        "--conf_yml",
                        required=True,
                        help="yaml config file which defines input and output classes and files")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    conf = args.conf_yml
    with_overwrite = args.with_overwrite

    do(conf, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("mpi_aggregate_morph start...")
        main()
        logger.info("mpi_aggregate_morph done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
