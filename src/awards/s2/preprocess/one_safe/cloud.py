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
from awards.s2.preprocess.core import union_mask
from awards.s2.preprocess.one_safe import fmask, scl_mask
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


def do(safe_dir, with_overwrite=False, with_harmonized=False):
    logger.info("process safe_dir: %s" % safe_dir)
    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_CLD_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return

    logger.info("process_one_safe, fmask...")
    fmask_cld_20m, fmask_cld_10m = fmask.do(safe_dir, with_overwrite, with_harmonized=with_harmonized)

    logger.info("process_one_safe, scl_mask...")
    scl_cld_20m, scl_cld_10m, final_cld_msk_20m, final_cld_msk_10m = scl_mask.do(safe_dir, with_overwrite)

    logger.info("process_one_safe, union fmask and scl_mask 20m...")
    union_mask.do(fmask_cld_20m, scl_cld_20m, outfile=final_cld_msk_20m, with_overwrite=with_overwrite)

    logger.info("process_one_safe, union fmask and scl_mask 10m...")
    union_mask.do(fmask_cld_10m, scl_cld_10m, outfile=final_cld_msk_10m, with_overwrite=with_overwrite)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_CLD_SUCCESS)
    logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE")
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
        logger.info("cloud starting...")
        main()
        logger.info("cloud done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
