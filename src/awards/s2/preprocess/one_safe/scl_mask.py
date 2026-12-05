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

from awards.basic_process import resample
from awards.common import const, gdal_func
from awards.common.const import R10M, R20M
from awards.s2.preprocess.core import scl_mask
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(safe_dir, with_overwrite=False):
    logger.info("process safe_dir: %s" % safe_dir)

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_dir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    r20m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R20M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_dir, suffix=f"_AOT_{R10M}.jp2")

    cld_20m = "{0}/{1}_{2}_{3}.tif".format(r20m_outdir, prefix, const.STR_CLD_SCL, R20M)
    cld_10m = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.STR_CLD_SCL, R10M)  # scl mask cloud in 10m
    # final cloud mask (join with fmask, process later),
    final_cld_msk_10m = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.STR_CLD, R10M)
    final_cld_msk_20m = "{0}/{1}_{2}_{3}.tif".format(r20m_outdir, prefix, const.STR_CLD, R20M)

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_SCLMASK_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return cld_20m, cld_10m, final_cld_msk_20m, final_cld_msk_10m

    # ---------------------------- 1. build msk from scl
    logger.info("cloud mask from SCL 20m...")
    scl = "{0}/{1}_SCL_{2}.jp2".format(r20m_indir, prefix, R20M)
    scl_mask.do(scl, cld_20m, with_overwrite=with_overwrite)

    # ---------------------------- 2. jp2 to tif for save purpose
    logger.info("SCL 20m jp2 to tif...")
    scl_tif = "{0}/{1}_SCL_{2}.tif".format(r20m_outdir, prefix, R20M)
    gdal_func.convert_to_tif(scl, scl_tif, with_overwrite=with_overwrite)

    # ----------- 3. resample to 10m
    logger.info("resample scl cloud mask from r20m to r10m...")
    resample.do(cld_20m, 10, cld_10m, with_overwrite=with_overwrite)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_SCLMASK_SUCCESS)
    logger.info("process done: %s" % flag_file)
    return cld_20m, cld_10m, final_cld_msk_20m, final_cld_msk_10m


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for SCL cloud mask output")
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
        logger.info("one_safe scl_mask starting...")
        main()
        logger.info("one_safe scl_mask done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
