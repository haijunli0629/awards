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
import shutil
import sys
import time

from awards.common.const import SAFE_SUFFIX
from awards.util import file_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


SLEEP_SEC = 0.1


def do(indir, cld_threshold=100.0, is_move=False, outdir=None):
    if outdir is None:
        outdir = "%s.cld.%s" % (indir, cld_threshold)
    if is_move:
        file_util.mkdir(outdir)

    ini_dirs = file_util.list_dirs(indir, SAFE_SUFFIX, recursive=True)
    for dir_path in ini_dirs:
        xml = "%s/MTD_MSIL2A.xml" % dir_path
        cld = S2MetaUtil.parse_cloud_coverage(xml)
        # logger.debug("cld: %s, cld_threshold: %s" % (cld, cld_threshold))
        if cld >= cld_threshold and is_move:
            logger.info("cld: %0.1f, cld_threshold: %s, move, src: %s, outdir: %s" %
                        (cld, cld_threshold, dir_path, outdir))
            shutil.move(dir_path, outdir)
        # sleep in seconds
        time.sleep(SLEEP_SEC)


def main():
    parser = argparse.ArgumentParser(description="check SAFE tile based on cloud coverage threshold")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-v",
                        "--value_of_cloud",
                        type=float,
                        required=False,
                        help="cloud coverage threshold, default: 100.0")
    parser.add_argument("--with-move",
                        dest="is_move",
                        action='store_true',
                        help="whether to move SAFE tiles whose cloud coverage is greater than the threshold into "
                             "outdir, default is False")
    parser.add_argument("-o",
                        "--outdir",
                        required=False,
                        help="output dir, default: ${indir}.cld.${thresold}")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    value_of_cloud = args.value_of_cloud
    is_move = args.is_move
    outdir = args.outdir

    do(indir, value_of_cloud, is_move, outdir)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
