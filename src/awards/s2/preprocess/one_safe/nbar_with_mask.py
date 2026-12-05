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

# to add py scripts root dir into system path
import shutil
import sys
import tempfile
from datetime import datetime

from awards.basic_process import band_math_range, validate_tiff
from awards.common import const
from awards.common.const import R10M
from awards.s2.preprocess.core import apply_mask
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def validate_nbar_msked(safe_dir):
    logger.info("validate_nbar_msked safe_dir: %s" % safe_dir)

    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_NBAR_MSKED, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("nbar_masked already deleted, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return True

    """
    apply cloud mask on NBAR files directly, output files are in 'R10M/out'
    :param safe_dir:
    :param with_overwrite:
    :return:
    """
    # resolution = "10m"
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_NBAR_B02_Masked_{R10M}.tif")

    invalid_list = []
    for band in const.S2_NBAR_BAND_LIST:
        nbar_msked_file = "{0}/{1}_{2}_Masked_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        valid = validate_tiff.do(nbar_msked_file)
        if not valid:
            invalid_list.append(nbar_msked_file)
            logger.error(f"invalid file found and removed: {nbar_msked_file}")
            file_util.rmdir(nbar_msked_file)

    valid = len(invalid_list) == 0
    if not valid:
        flags = file_util.list_files(safe_dir, const.SUFFIX_NBAR_MASKED_SUCCESS, recursive=False)
        for flag in flags:
            logger.error(f"invalid file found in safe_dir: {safe_dir}, remove flag: {flag}")
            file_util.rmdir(flag)
    return valid


def do(safe_dir, with_overwrite=False, with_range_limit=True):
    logger.info("process safe_dir: %s" % safe_dir)

    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_NBAR_MSKED, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("nbar_masked already deleted, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_NBAR_MASKED_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return
    """
    apply cloud mask on NBAR files directly, output files are in 'R10M/out'
    :param safe_dir:
    :param with_overwrite:
    :return:
    """
    # resolution = "10m"
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_NBAR_B02_{R10M}.tif")
    # prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_Cld_{R10M}.tif")
    final_cld_msk = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.STR_CLD, R10M)

    #if not file_util.exists(final_cld_msk):
    #    raise ValueError("cloud mask not exists: %s" % final_cld_msk)

    for band in const.S2_NBAR_BAND_LIST:
        basename = "%s_%s_%s" % (prefix, band, R10M)
        infile = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        outfile = "{0}/{1}_{2}_Masked_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue

        with tempfile.NamedTemporaryFile(prefix="%s%s.Valid." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
            tmp_valid_file = fp.name
            if with_range_limit:
                logger.info("nbar_with_mask, band_math_range (%s)..." % band)
                band_math_range.do(infile, tmp_valid_file)
            else:
                shutil.copyfile(infile, tmp_valid_file)

            logger.info("nbar_with_mask, apply msk (%s)..." % band)
            apply_mask.do(tmp_valid_file, final_cld_msk, outfile, dtype=const.Int16, nodata=const.Int16_NoData,
                          with_overwrite=with_overwrite)
            os.chmod(outfile, 0o644)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_NBAR_MASKED_SUCCESS)
    logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE, NBAR with mask")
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

    logger.debug("nbar_with_mask, indir: %s" % (indir))
    do(indir, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe nbar_with_mask nbar starting...")
        main()
        logger.info("one_safe nbar_with_mask nbar done, running_time: %s" % (datetime.now() - begin_time))
        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)

