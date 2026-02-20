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

from awards.common import const, gdal_func
from awards.util import args_util

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="generate RGB thumbnail by r/g/b input file")
    parser.add_argument("-r",
                        "--red",
                        required=True,
                        help="input file: red")
    parser.add_argument("-g",
                        "--green",
                        required=True,
                        help="input file: green")
    parser.add_argument("-b",
                        "--blue",
                        required=True,
                        help="input file: blue")
    parser.add_argument("-o",
                        "--outfile",
                        required=False,
                        help="output file")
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
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    red = args.red
    green = args.green
    blue = args.blue
    outfile = args.outfile
    srcNodata = args.srcNodata
    vrtNodata = args.vrtNodata
    with_overwrite = args.with_overwrite

    gdal_func.gen_rgb_thumb(red, green, blue, outfile, scaleParams=[0, 5000, 0, 255], with_overwrite=with_overwrite,
                            srcNodata=srcNodata, vrtNodata=vrtNodata)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
