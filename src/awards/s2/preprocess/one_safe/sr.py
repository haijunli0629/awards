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
from datetime import datetime

from awards.common import const
from awards.s2.preprocess.one_safe import r10m, r20m
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


def do(safe_dir, with_overwrite=False, with_cld_mask=False, with_harmonized=False):
    logger.info("process safe_dir: %s" % safe_dir)
    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_SR_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return

    logger.info("process r10m...")
    r10m.do(safe_dir, with_overwrite=with_overwrite, with_cld_mask=with_cld_mask, with_harmonized=with_harmonized)

    logger.info("process r20m...")
    r20m.do(safe_dir, with_overwrite=with_overwrite, with_cld_mask=with_cld_mask, with_harmonized=with_harmonized)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_SR_SUCCESS)
    logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE, generate SR output with cloud mask")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    with_overwrite = args.with_overwrite

    do(indir, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe sr starting...")
        main()
        logger.info("one_safe sr done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
