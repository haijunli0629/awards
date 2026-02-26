#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2026/01/14 21:39
#
#

import argparse
import logging

import joblib

from awards.common import yml_logging

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="get model parameters from model file")
    parser.add_argument("-m",
                        "--model_file",
                        required=True,
                        help="model filepath")

    args = parser.parse_args()

    model_file = args.model_file
    logger.info("model_file: %s" % model_file)

    model = joblib.load(model_file)
    logger.info("model params: %s" % model.get_params())


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
