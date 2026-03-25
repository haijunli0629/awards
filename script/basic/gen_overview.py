#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
#

import argparse
import logging
import sys
from datetime import datetime

from osgeo import gdal

from awards.common import gdal_func, yml_logging

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile):
    gdal_func.build_overview(infile)


def main():
    parser = argparse.ArgumentParser(description="build overview for file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile

    do(infile)


if __name__ == '__main__':
    try:
        logger.info("gen_overview starting...")
        begin_time = datetime.now()
        main()
        logger.info("gen_overview all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
