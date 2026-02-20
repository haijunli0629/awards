#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import argparse
import logging
import sys

from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


def do(indir, pattern=".tif", with_recursive=False):
    tmp_files = file_util.list_files(root=indir, suffix=".tif", recursive=with_recursive)
    cnt = 0
    if pattern != ".tif":
        for a_file in tmp_files:
            filename = file_util.get_filename_in_path(a_file)
            if pattern in filename:
                cnt += 1
    else:
        cnt = len(tmp_files)
    logger.info(f"cnt: {cnt}, indir: {indir}, pattern: {pattern}, recursive: {with_recursive}")


def main():
    parser = argparse.ArgumentParser(description="get count of tiff files indir")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-p",
                        "--pattern",
                        required=False,
                        default=".tif",
                        help="input prob tif patten in unix style, default: .tif")
    args_util.add_arg_for_recursive(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    pattern = args.pattern
    with_recursive = args.with_recursive

    do(indir, pattern, with_recursive)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
