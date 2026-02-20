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
from datetime import datetime

from awards.common.const import R10M
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


def do(in_safe_dir):
    subdir = next(os.walk(in_safe_dir + "/GRANULE"))[1][0]
    ini_out_r10m_dir = f"{in_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out.ard"
    tgt_out_r10m_dir = f"{in_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out"
    if not file_util.exists(ini_out_r10m_dir):
        logger.warning(f"out.ard ({ini_out_r10m_dir}) not exists, skip.")
        return 
    logger.info(f"rename dir: {ini_out_r10m_dir}")
    os.rename(ini_out_r10m_dir, tgt_out_r10m_dir)


def main():
    parser = argparse.ArgumentParser(description="rename out.ard")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir

    do(indir)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe tmp_rename_out starting...")
        main()
        logger.info("one_safe tmp_rename_out done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)

