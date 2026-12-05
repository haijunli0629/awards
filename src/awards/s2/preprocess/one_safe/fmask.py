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

from fmask_l2a import s2mask

from awards.basic_process import resample
from awards.common import const, func
from awards.common.const import R10M, R20M
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil
from awards.vi.vi_common import BASIC_CMD_WITHOUT_TYPE

logger = logging.getLogger(__name__)
# 0-null, 1-clear, 2-cloud, 3-cloud shadow, 4-snow, 5-water
CLOUD_IDS = [2, 3, 4]


def merge_cld_class(infile, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return

    logger.debug("merge_cld_class, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)

    other_args = ' --type=Byte --NoDataValue=255 --hideNoData'
    expression = 'numpy.where(A == 0, 255, numpy.where(numpy.isin(A, {0}), 1, 0))'.format(CLOUD_IDS)
    cmd_args = ' -A %s --A_band=1 --outfile=%s --calc="%s"' % (infile, outfile, expression)
    cmd = [BASIC_CMD_WITHOUT_TYPE + other_args + cmd_args]
    func.run_cmd(cmd, shell=True)


def do(safe_dir, with_overwrite=False, with_harmonized=False):
    logger.info("process safe_dir: %s" % safe_dir)
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_dir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
    r20m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R20M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_dir, suffix=f"_AOT_{R10M}.jp2")

    cld_20m = "%s/%s_%s_%s.tif" % (r20m_outdir, prefix, const.STR_CLD_FMASK, R20M)
    cld_10m = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.STR_CLD_FMASK, R10M)  # fmask cloud in 10m

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_FMASK_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return cld_20m, cld_10m

    # ----------- 1. generate fmask cloud file in 20m
    logger.info("generate fmask cloud r20m...")
    cld_20m_cat = "%s/%s_%s_%s.tif" % (r20m_outdir, prefix, const.STR_CLD_FMASK_CAT, R20M)  # fmask cloud in 20m
    angles_file = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLES, R10M)
    if not with_overwrite and file_util.exists(cld_20m_cat):
        logger.warning("fmask cloud r20m already exists (%s), skip." % cld_20m_cat)
    else:
        s2mask.do(safedir=safe_dir,
                  outfile=cld_20m_cat,
                  with_custom_angles=True,
                  angles_file=angles_file,
                  cld_buffer_pix=5,
                  shadow_buffer_pix=5,
                  with_harmonized=with_harmonized)

        # test for default fmask buffer size: strict rule
        # s2mask.do(safedir=safe_dir,
        #           outfile=cld_20m_cat,
        #           with_custom_angles=True,
        #           angles_file=angles_file)

    # ----------- 2. merge into binary cloud mask
    # merge classes: 0-null, 1-clear, 2-cloud, 3-cloud shadow, 4-snow, 5-water
    logger.info("merge classes for fmask cloud from r20m...")
    merge_cld_class(cld_20m_cat, cld_20m, with_overwrite=with_overwrite)

    # ----------- 3. resample to 10m
    logger.info("resample fmask cloud from r20m to r10m...")
    resample.do(cld_20m, 10, cld_10m, with_overwrite=with_overwrite)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_FMASK_SUCCESS)
    logger.info("process done: %s" % flag_file)
    return cld_20m, cld_10m


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for Fmask output")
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
        logger.info("one_safe fmask starting...")
        main()
        logger.info("one_safe fmask done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
