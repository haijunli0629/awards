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
import os
import sys
import tempfile

from awards.common import const, func, gdal_func
from awards.util import args_util, file_util

NEIGHBOUR_4_PIXELS = 4
NEIGHBOUR_8_PIXELS = 8

from awards.common import yml_logging

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def do(infile, threshold, neighbour, outfile, with_overwrite=False, with_overview=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    logger.info("bin_sieve running, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        sieve_cmd = ["gdal_sieve.py -st %s -%s -of GTiff %s %s" %
                     (threshold, neighbour, infile, tmp_outfile)]
        logger.info("run sieve_cmd: %s" % sieve_cmd)
        if func.run_cmd(sieve_cmd, shell=True):
            translate_cmd = ["gdal_translate -ot Byte -of GTiff -co COMPRESS=LZW -co TILED=YES -co BIGTIFF=YES %s %s"
                             % (tmp_outfile, outfile)]
            logger.info("run translate_cmd: %s" % translate_cmd)
            if func.run_cmd(translate_cmd, shell=True):
                if with_overview:
                    logger.info("run build_overview...")
                    gdal_func.build_overview(outfile)
                os.chmod(outfile, 0o644)

    logger.info("binary sieve done...")


def main():
    parser = argparse.ArgumentParser(description="sieve for binary map")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-ts",
                        "--threshold",
                        type=int,
                        required=True,
                        help="threshold of pixels to sieve")
    parser.add_argument("-tsn",
                        "--neighbour",
                        type=int,
                        required=False,
                        help="neighbour of pixels (4/8), default: 4")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    neighbour = args.neighbour
    threshold = args.threshold
    with_overwrite = args.with_overwrite

    if neighbour is None:
        neighbour = NEIGHBOUR_4_PIXELS
    do(infile, threshold, neighbour, outfile, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
