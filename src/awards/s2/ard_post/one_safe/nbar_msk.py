#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#import argparse
import logging
import os
import sys
import tempfile
from datetime import datetime

from awards.basic_process import band_math_range, resample
from awards.common import const
from awards.common.const import NBAR_PREFIX, R10M, R20M
from awards.s2.preprocess.core import apply_mask, scl_mask, union_mask
from awards.s2.preprocess.one_safe import fmask
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)

"""
process NBAR from ARD
1. build union cloud mask from 20-m QA layers
2. resample 20-m NBAR to 10-m
3. apply cloud mask on 10-m NBAR -> NBAR_Masked
4. biweekly composite on NBAR_Masked
"""


def _build_cld_msk_10m(r10m_outdir, r20m_outdir, prefix, with_overwrite=False):
    fmask_cld_20m = "%s/%s_%s_%s.tif" % (r20m_outdir, prefix, const.STR_CLD_FMASK, R20M)
    fmask_cld_10m = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.STR_CLD_FMASK, R10M)  # fmask cloud in 10m
    fmask_cld_20m_cat = "%s/%s_%s_%s.tif" % (r20m_outdir, prefix, const.STR_CLD_FMASK_CAT, R20M)  # fmask cloud in 20m

    scl = "{0}/{1}_SCL_{2}.tif".format(r20m_outdir, prefix, R20M)
    scl_cld_20m = "{0}/{1}_{2}_{3}.tif".format(r20m_outdir, prefix, const.STR_CLD_SCL, R20M)
    scl_cld_10m = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.STR_CLD_SCL, R10M)  # scl mask cloud in 10m

    final_cld_msk_10m = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.STR_CLD, R10M)

    # ----------- 2. merge into binary cloud mask
    # merge classes: 0-null, 1-clear, 2-cloud, 3-cloud shadow, 4-snow, 5-water
    logger.info("merge classes for fmask cloud from r20m...")
    fmask.merge_cld_class(fmask_cld_20m_cat, fmask_cld_20m, with_overwrite=with_overwrite)

    # ----------- 3. resample to 10m
    logger.info("resample fmask cloud from r20m to r10m...")
    resample.do(fmask_cld_20m, 10, fmask_cld_10m, with_overwrite=with_overwrite)

    # ---------------------------- 1. build msk from scl
    logger.info("cloud mask from SCL 20m...")
    scl_mask.do(scl, scl_cld_20m, with_overwrite=with_overwrite)

    # ----------- 3. resample to 10m
    logger.info("resample scl cloud mask from r20m to r10m...")
    resample.do(scl_cld_20m, 10, scl_cld_10m, with_overwrite=with_overwrite)

    logger.info("union fmask and scl_mask 10m...")
    union_mask.do(fmask_cld_10m, scl_cld_10m, outfile=final_cld_msk_10m, with_overwrite=with_overwrite)


def _resample_nbar_20m(r10m_outdir, r20m_outdir, prefix, with_overwrite=False):
    nbar_list_20m = [NBAR_PREFIX + sr for sr in const.S2_SR_LIST_20m]
    for band in nbar_list_20m:
        logger.info("r20m, resample band (%s) to r10m..." % band)
        infile = "{0}/{1}_{2}_{3}.tif".format(r20m_outdir, prefix, band, R20M)
        outfile = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skipping... file: %s" % outfile)
            continue
        resample.do(infile, 10, outfile, with_overwrite=with_overwrite)


def _nbar_msk_10m(r10m_outdir, prefix, with_overwrite=False):
    final_cld_msk = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.STR_CLD, R10M)
    if not file_util.exists(final_cld_msk):
        raise ValueError("cloud mask not exists: %s" % final_cld_msk)

    nbar_10m_list = [NBAR_PREFIX + sr for sr in const.S2_SR_LIST]
    for band in nbar_10m_list:
        basename = "%s_%s_%s" % (prefix, band, R10M)
        infile = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        outfile = "{0}/{1}_{2}_Masked_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skipping... file: %s" % outfile)
            continue

        with tempfile.NamedTemporaryFile(prefix="%s%s.Valid." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp2:
            tmp_valid_file = fp2.name
            logger.info("r10m, band_math_range (%s)..." % band)
            band_math_range.do(infile, tmp_valid_file)

            logger.info("r10m, apply msk (%s)..." % band)
            # apply_mask.do(tmp_valid_file, final_cld_msk, tmp_masked)
            apply_mask.do(tmp_valid_file, final_cld_msk, outfile)


def do(safe_dir, with_overwrite=False):
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    in_r10m_dir = f"{safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out"
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(in_r10m_dir, suffix=f"_NBAR_B02_{R10M}.tif")

    r10m_outdir = f"{safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out"
    r20m_outdir = f"{safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R20M}/out"

    _build_cld_msk_10m(r10m_outdir, r20m_outdir, prefix, with_overwrite)

    _resample_nbar_20m(r10m_outdir, r20m_outdir, prefix, with_overwrite)

    _nbar_msk_10m(r10m_outdir, prefix, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE, NBAR mask")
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
        logger.info("one_safe nbar_msk starting...")
        main()
        logger.info("one_safe nbar_msk done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)

