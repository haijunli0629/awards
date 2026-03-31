#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# mask file
# 0 - clear
# 1 - cloud
# 255 - nodata
#

import argparse
import logging
import sys

from awards.common import func
from awards.util import morph_util
from awards.util.morph_util import kernel

logger = logging.getLogger(__name__)


def do(infile, outfile, kernel_pix):
    func.mkdir_for_file(outfile)
    logger.debug("morph_on_msk, infile: %s, outfile: %s" % (infile, outfile))
    # n = 3
    # kernel = np.ones((n, n), np.uint8)
    # outfile = outfile.replace(".tif", f".kernel.{n}.tif")
    morph_util.closing_and_opening(infile, outfile, kernel(kernel_pix), kernel(kernel_pix))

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
    parser.add_argument("-k",
                        "--kernel",
                        required=False,
                        default=5,
                        type=int,
                        help="")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    kernel = args.kernel

    do(infile, outfile, kernel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
