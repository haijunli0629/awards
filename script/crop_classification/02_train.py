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

from awards.common import yml_logging
from awards.ml.rf import train
from awards.ml.rf.core.basic import RANDOM_STATE, add_model_args_to_group, build_model_param_from_args
from awards.util import args_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="train model, save model/metrics")
    parser.add_argument("-i",
                        "--in_csv",
                        required=True,
                        help="input csv file")
    parser.add_argument("-n",
                        "--model_name",
                        required=True,
                        help="model name")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir for model and csv files")
    parser.add_argument("-c",
                        "--conf",
                        required=True,
                        help="config file which defines metrics list")
    parser.add_argument("-r",
                        "--random_state",
                        required=False,
                        type=int,
                        default=RANDOM_STATE,
                        help="config file which defines metrics list")
    parser.add_argument("--with-default-weight",
                        dest="with_default_weight",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args_util.add_arg_for_overwrite(parser)

    model_param_group = parser.add_argument_group(title="model params")
    add_model_args_to_group(model_param_group)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.info("Args: %s" % vars(args))
    in_csv = args.in_csv
    model_name = args.model_name
    outdir = args.outdir
    conf = args.conf
    random_state = args.random_state
    with_overwrite = args.with_overwrite
    with_default_weight = args.with_default_weight

    # model params
    model_param = build_model_param_from_args(args)
    train.do(in_csv, model_name, outdir, conf, random_state, model_param, with_overwrite=with_overwrite,
       with_default_weight=with_default_weight)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("start...")

        main()

        logger.info("done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
