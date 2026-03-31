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

from awards.basic_process import harmonize_l2a
from awards.common import const
from awards.common.const import R10M, R20M
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)

"""
harmonize jp2 if needed (baseline >=4.00)
backup original jp2 files as *.ini.jp2
the harmonized jp2 files as *.jp2, which will be used in the following process (Fmask, SR)
"""


def need_harmonize(safe_dir):
    safe_name = file_util.get_filename_in_path(safe_dir)
    baseline = S2SafeDirUtil.parse_baseline(safe_name)
    res = baseline >= const.DN_SHIFT_BASELINE
    logger.debug(f"baseline: {baseline}, need_harmonize: {res}")
    return res


def do(safe_dir, with_overwrite=False):
    logger.info("process jp2, safe_dir: %s" % safe_dir)
    # harmonize DN when baseline >= 4.00 (N0400)
    with_harmonize = need_harmonize(safe_dir)
    if not with_harmonize:
        return with_harmonize

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_JP2_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return with_harmonize

    logger.info("process jp2, r10m...")
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")

    for band in const.S2_SR_LIST_10m:
        logger.debug("r10m, %s..." % band)
        basename = "%s_%s_%s" % (prefix, band, R10M)
        jp2 = "{0}/{1}.jp2".format(r10m_indir, basename)
        harmonized_jp2 = "{0}/{1}.{2}.jp2".format(r10m_indir, basename, const.STR_HARMONIZED)
        if not with_overwrite:
            if file_util.exists(harmonized_jp2):
                logger.warning(f"already processed, skip: {harmonized_jp2}")
                continue
        harmonize_l2a.do(infile=jp2, outfile=harmonized_jp2)

    logger.info("process jp2, r20m...")
    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    for band in const.S2_SR_LIST_20m:
        logger.debug("r20m, %s..." % band)
        basename = "%s_%s_%s" % (prefix, band, R20M)
        jp2 = "{0}/{1}.jp2".format(r20m_indir, basename)
        harmonized_jp2 = "{0}/{1}.{2}.jp2".format(r20m_indir, basename, const.STR_HARMONIZED)
        if not with_overwrite:
            if file_util.exists(harmonized_jp2):
                logger.warning(f"already processed, skip: {harmonized_jp2}")
                continue
        harmonize_l2a.do(infile=jp2, outfile=harmonized_jp2)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_JP2_SUCCESS)
    logger.info("process done: %s" % flag_file)
    return with_harmonize


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE, harmonize L2A")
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
        logger.info("one_safe jp2 starting...")
        main()
        logger.info("one_safe jp2 done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
