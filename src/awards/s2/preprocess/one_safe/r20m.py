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

from awards.basic_process import band_math_range, gen_rgb_thumbnail, resample
from awards.common import const
from awards.common.const import R10M, R20M
from awards.s2.preprocess.core import apply_mask
from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(safe_dir, with_thumb=False, with_overwrite=False, with_cld_mask=False, with_range_limit=False,
       with_harmonized=False):
    """
    resample jp2 files from 20m to 10m, apply cloud mask, output files are in 'R10M/out'
    :param with_cld_mask:
    :param safe_dir:
    :param with_thumb:
    :param with_overwrite:
    :return:
    """
    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    r20m_outdir = "{0}/out".format(r20m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")
    final_cld_msk = "{0}/{1}_{2}_{3}.tif".format(r20m_outdir, prefix, const.STR_CLD, R20M)

    if with_cld_mask and not file_util.exists(final_cld_msk):
        raise ValueError("with_cld_mask is true but cloud mask not exists: %s" % final_cld_msk)

    logger.info(f"r20m, safe_dir: {safe_dir}, with-thumb: {with_thumb}, with-ovewrite: {with_overwrite},"
                f"with-cld-mask: {with_cld_mask}, with-range-limit: {with_range_limit}, "
                f"with-harmonized: {with_harmonized}")

    if with_thumb:
        logger.debug("r20m, generate RGB thumbnail...")
        gen_rgb_thumbnail.do(r20m_indir, R20M, red="B8A", green="B04", blue="B03")

    for band in const.S2_SR_LIST_20m:
        logger.debug("r20m, %s..." % band)
        basename = "%s_%s_%s" % (prefix, band, R20M)
        # resample 20m jp2 to 10m tif
        # r20m jp2
        if with_harmonized:
            infile = "{0}/{1}.{2}.jp2".format(r20m_indir, basename, const.STR_HARMONIZED)
        else:
            infile = "{0}/{1}.jp2".format(r20m_indir, basename)
        outfile = "{0}/{1}_SR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)  # r10m tif
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue

        with tempfile.NamedTemporaryFile(prefix="%s%s.Valid." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp2:
            tmp_valid_file = fp2.name
            if with_range_limit:
                logger.debug("r20m, band_math_range (%s)..." % band)
                band_math_range.do(infile, tmp_valid_file)
            else:
                shutil.copyfile(infile, tmp_valid_file)

            with tempfile.NamedTemporaryFile(prefix="%s%s.Valid.Masked." % (const.PREFIX_TMP, basename),
                                             suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
                tmp_masked = fp.name
                if with_cld_mask:
                    logger.debug("r20m, apply msk (%s)..." % band)
                    # apply_mask.do(tmp_valid_file, final_cld_msk, tmp_masked)
                    apply_mask.do(tmp_valid_file, final_cld_msk, tmp_masked)
                else:
                    shutil.copyfile(tmp_valid_file, tmp_masked)

                logger.debug("r20m, resample sr bands (%s) to r10m..." % band)
                resample.do(tmp_masked, 10, outfile, with_overwrite=True)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE R20m")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of SAFE directory")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir

    logger.debug("r20m, indir: %s" % (indir))
    do(indir)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
