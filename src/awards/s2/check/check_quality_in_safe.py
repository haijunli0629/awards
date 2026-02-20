#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import logging
import sys

from awards.common import const
from awards.s2.check import check_lost_packs_in_safe
from awards.util import file_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


def do(safe_dir):
    flags = file_util.list_files(safe_dir, suffix=const.FLAG_GENERAL_QUALITY, recursive=False)
    cnt = len(flags)
    if cnt != 0 or cnt != 1:
        raise ValueError(f"cnt flags is neither 0 nor 1: {cnt}")
    if len(flags) == 1:
        flag = flags[0]
        logger.warning(f"found flag: {flag}")
        filename = file_util.get_filename_in_path(flag)
        pass_or_fail = filename.split(".")[0]
    else:
        xml = f"{safe_dir}/MTD_MSIL2A.xml"
        pass_or_fail = S2MetaUtil.parse_general_quality(xml)
        flag = f"{safe_dir}/{pass_or_fail}.{const.FLAG_GENERAL_QUALITY}"
        file_util.touch(flag)

    occured = False
    num_lost_packs = 0
    if pass_or_fail == "FAILED":
        occured = True
        _, safe_dir, num_lost_packs = check_lost_packs_in_safe.do(safe_dir)
        logger.error(f"safe: {safe_dir}, quality_check: {pass_or_fail}, num_lost_packs: {num_lost_packs}")

    return occured, safe_dir, pass_or_fail, num_lost_packs


def main():
    parser = argparse.ArgumentParser(description="check if quality check for SAFE is passed or failed")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="SAFE dir")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir

    do(indir)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
