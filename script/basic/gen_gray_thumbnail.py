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
import os
import sys

from awards.common import gdal_func, yml_logging
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="generate gray thumbnail with single band")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=False,
                        help="output file, default: $infile.thumb.jpg")
    parser.add_argument("-srcNodata",
                        "--srcNodata",
                        required=False,
                        type=float,
                        default=None,
                        help="srcNodata")
    parser.add_argument("-vrtNodata",
                        "--vrtNodata",
                        required=False,
                        type=float,
                        default=None,
                        help="vrtNodata")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    outfile = args.outfile
    srcNodata = args.srcNodata
    vrtNodata = args.vrtNodata
    with_overwrite = args.with_overwrite

    if outfile is None:
        outfile = f"{os.path.splitext(infile)[0]}.thumb.jpg"
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile exist, skipping: %s" % outfile)
    else:
        gdal_func.gen_gray_thumb(infile, outfile, with_overwrite=with_overwrite,
                                 srcNodata=srcNodata, vrtNodata=vrtNodata)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
