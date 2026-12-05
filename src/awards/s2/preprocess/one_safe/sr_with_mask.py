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
import shutil
import sys
import tempfile
from datetime import datetime

from awards.basic_process import band_math_range
from awards.common import const
from awards.common.const import R10M
from awards.s2.preprocess.core import apply_mask
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(safe_dir, with_overwrite=False, with_range_limit=True):
    logger.info("process safe_dir: %s" % safe_dir)

    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_SR_MSKED, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("sr already deleted, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_SR_MASKED_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return

    # resolution = "10m"
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")
    final_cld_msk = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.STR_CLD, R10M)

    if not file_util.exists(final_cld_msk):
        raise ValueError("cloud mask not exists: %s" % final_cld_msk)

    for band in const.S2_SR_LIST:
        basename = "%s_%s_%s" % (prefix, band, R10M)
        infile = "{0}/{1}_SR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        outfile = "{0}/{1}_SR_{2}_Masked_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue

        with tempfile.NamedTemporaryFile(prefix="%s%s.Valid." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
            tmp_valid_file = fp.name
            if with_range_limit:
                logger.info("sr_with_mask, band_math_range (%s)..." % band)
                band_math_range.do(infile, tmp_valid_file)
            else:
                shutil.copyfile(infile, tmp_valid_file)

            logger.info("sr_with_mask, apply msk (%s)..." % band)
            apply_mask.do(tmp_valid_file, final_cld_msk, outfile, with_overwrite=with_overwrite)
            os.chmod(outfile, 0o644)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_SR_MASKED_SUCCESS)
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
        logger.info("one_safe sr_with_mask starting...")
        main()
        logger.info("one_safe sr_with_mask done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
