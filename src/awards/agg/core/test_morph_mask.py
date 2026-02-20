#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/04/10 19:11
#
#

import argparse
import logging
import sys

from awards.common import func
from awards.util import morph_util
from awards.util.morph_util import kernel

logger = logging.getLogger(__name__)


def do(infile, outfile, close_kernel, open_kernel):
    func.mkdir_for_file(outfile)
    logger.debug("morph_on_msk, infile: %s, outfile: %s" % (infile, outfile))
    # n = 3
    # kernel = np.ones((n, n), np.uint8)
    # outfile = outfile.replace(".tif", f".kernel.{n}.tif")
    morph_util.closing_and_opening(infile, outfile, kernel(close_kernel), kernel(open_kernel))

    outfile = outfile.replace(".tif", ".open.close.tif")
    morph_util.opening_and_closing(infile, outfile, kernel(close_kernel), kernel(open_kernel))

    # n = 5
    # kernel = np.ones((n, n), np.uint8)
    # outfile = outfile.replace(".tif", f".kernel.{n}.tif")
    # morph_util.closing_and_opening(infile, outfile, kernel)


def main():
    parser = argparse.ArgumentParser(description="morphology on cloud mask")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-close_kernel",
                        "--close_kernel",
                        required=False,
                        default=5,
                        type=int,
                        help="")
    parser.add_argument("-open_kernel",
                        "--open_kernel",
                        required=False,
                        default=5,
                        type=int,
                        help="")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    close_kernel = args.close_kernel
    open_kernel = args.open_kernel

    do(infile, outfile, close_kernel, open_kernel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)