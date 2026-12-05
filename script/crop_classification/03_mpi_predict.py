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
from awards.ml.rf import mpi_predict
from awards.ml.rf.core.rf_img import RfMetMultiDirImgSpace
from awards.util import args_util, rf_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

IS_CHUNK_MODE = False
BATCH_SIZE_IN_HEIGHT = 1000
# only be used with chunk_mode, 14 mins for 1km mosaic tile
MEMORY_LIMIT_MB = 64
_1MB = 1024 * 1024
_1GB = 1024 * _1MB
PROB_THRESHOLD = 0.5


def main():
    parser = argparse.ArgumentParser(description="apply model to predict/classification and generate tif")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="utm tile, e.g. 51TYN")
    parser.add_argument("-im",
                        "--in_model",
                        required=True,
                        help="input model to be applied to tiff")
    parser.add_argument("-ot",
                        "--out_tif",
                        required=True,
                        help="output tiff for prediction")
    parser.add_argument("-c",
                        "--conf",
                        required=True,
                        help="config file which defines metrics list")
    parser.add_argument("--chunk_mode",
                        dest="is_chunk_mode",
                        action='store_true',
                        help="whether to calculate in chunks, default is False")
    parser.add_argument("-memory_limit_mb",
                        "--memory_limit_mb",
                        type=int,
                        required=False,
                        help="single chunk input data memory limit in Mb, should be integer, default is 64 Mb, "
                             "only will be used when is_chunk_mode is True")
    parser.add_argument("--with-prob",
                        dest="with_prob",
                        action='store_true',
                        help="whether to predict with probability layer, default: False")
    parser.add_argument("--with-prob-se",
                        dest="with_prob_se",
                        action='store_true',
                        help="whether to predict with probability standard error layer, default: False")
    parser.add_argument("-ot_prob",
                        "--prob_out_tif",
                        required=False,
                        help="output tiff for probability layer")
    parser.add_argument("-ot_prob_se",
                        "--prob_se_out_tif",
                        required=False,
                        help="output tiff for probability standard error layer")
    parser.add_argument("-indir_met",
                        "--indir_met",
                        required=True,
                        help="base input dir of metrics for tiles (the block names are the sub-directories)")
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
    parser.add_argument("-n",
                        "--n_jobs",
                        type=int,
                        required=False,
                        default=1,
                        help="number of processes, a MPI process for each batch")
    parser.add_argument("-tgt_class_code",
                        "--tgt_class_code",
                        type=int,
                        default=1,
                        required=False,
                        help="target class code in prediction, default: 1; but for binary classification for corn "
                             "and soy: 1-corn, 2-soy")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    tile = args.tile
    indir_met = args.indir_met
    in_model = args.in_model
    out_tif = args.out_tif
    conf = args.conf
    is_chunk_mode = args.is_chunk_mode
    memory_limit_mb = args.memory_limit_mb
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_prob = args.with_prob
    with_prob_se = args.with_prob_se
    prob_out_tif = args.prob_out_tif
    prob_se_out_tif = args.prob_se_out_tif
    with_overwrite = args.with_overwrite
    tgt_class_code = args.tgt_class_code
    n_jobs = args.n_jobs

    indir_dict = {
        rf_util.STR_MET: indir_met,
    }
    rf_img_space = RfMetMultiDirImgSpace(tile, indir_dict, conf, with_dem=False)

    mpi_predict.do(rf_img_space, in_model, out_tif, conf,
       is_chunk_mode, memory_limit_mb, batch_size_in_height, batch_size_in_width,
       with_prob, prob_out_tif, with_prob_se, prob_se_out_tif, with_overwrite, tgt_class_code, n_jobs=n_jobs)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("start...")

        main()
        
        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
