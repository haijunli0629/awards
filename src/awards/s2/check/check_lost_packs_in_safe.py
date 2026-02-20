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

from awards.common import const
from awards.util import file_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


def do(safe_dir):
    flags = file_util.list_files(safe_dir, suffix=const.FLAG_NUM_OF_LOST_PACKS, recursive=False)
    cnt = len(flags)
    if cnt != 0 or cnt != 1:
        raise ValueError(f"cnt flags is neither 0 nor 1: {cnt}")
    if len(flags) == 1:
        flag = flags[0]
        logger.warning(f"found flag: {flag}")
        filename = file_util.get_filename_in_path(flag)
        num = int(filename.split(".")[0])
    else:
        datastrip_dir = f"{safe_dir}/DATASTRIP"
        meta_dirs = file_util.scan_dirs(datastrip_dir, prefix="DS_", recursive=False)
        meta_dir = meta_dirs[0]
        xml = f"{meta_dir}/MTD_DS.xml"
        num = S2MetaUtil.parse_num_lost_packets(xml)
        flag = f"{safe_dir}/{num}.{const.FLAG_NUM_OF_LOST_PACKS}"
        file_util.touch(flag)

    occured = False
    if num > 0:
        occured = True
        logger.error(f"safe: {safe_dir}, num_of_lost_packets: {num}")

    return occured, safe_dir, num


def main():
    parser = argparse.ArgumentParser(description="check if SAFE has lost packs in DATASTRIP metadata")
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
