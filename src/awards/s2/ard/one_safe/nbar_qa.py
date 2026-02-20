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
from datetime import datetime

from awards.basic_process import resample
from awards.common import const, gdal_func
from awards.common.const import NBAR_PREFIX, R10M, R20M
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(in_safe_dir, out_safe_dir, with_overwrite=False):
    """
    1. resample 10-m NBAR to 20-m for 20-m bands
    2. cp NBAR and QA bands to outdir
        - 10-m NBAR
        - 20-m NBAR
        - 20-m scl/fmask cloud categories
    """
    # resolution = "10m"
    subdir = next(os.walk(in_safe_dir + "/GRANULE"))[1][0]
    in_r10m_dir = f"{in_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out"
    in_r20m_dir = f"{in_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R20M}/out"
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(in_r10m_dir, suffix=f"_NBAR_B02_{R10M}.tif")

    out_r10m_dir = f"{out_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R10M}/out"
    out_r20m_dir = f"{out_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R20M}/out"
    file_util.mkdir(out_r10m_dir)
    file_util.mkdir(out_r20m_dir)

    # resample 10m to 20m for 20-m bands
    nbar_list_20m = [NBAR_PREFIX + sr for sr in const.S2_SR_LIST_20m]
    for band in nbar_list_20m:
        logger.info("resample to r20m, %s..." % band)
        # resample 10m to 20m tif
        infile = f"{in_r10m_dir}/{prefix}_{band}_{R10M}.tif"
        outfile = f"{out_r20m_dir}/{prefix}_{band}_{R20M}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue
        resample.do(infile, resolution=20, outfile=outfile, with_overwrite=True, nodata=const.Int16_NoData)

    # copy r10m directly
    nbar_list_10m = [NBAR_PREFIX + sr for sr in const.S2_SR_LIST_10m]
    for band in nbar_list_10m:
        logger.info("cp r10m directly, %s..." % band)
        infile = f"{in_r10m_dir}/{prefix}_{band}_{R10M}.tif"
        outfile = f"{out_r10m_dir}/{prefix}_{band}_{R10M}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue
        # normally, we should copy r10m directly, if the NBAR is alread UInt_16 with nodata of 0
        shutil.copyfile(infile, outfile)

    # copy QA bands directly
    # T22UCV_20201127T143829_SCL_20m.tif
    scl_20m = f"{prefix}_{const.STR_SCL}_{R20M}.tif"
    # T22UCV_20201127T143829_CldFmaskCat_20m.tif
    fmask_20m = f"{prefix}_{const.STR_CLD_FMASK_CAT}_{R20M}.tif"
    for filename in [scl_20m, fmask_20m]:
        logger.info("cp QA directly, %s..." % filename)
        infile = f"{in_r20m_dir}/{filename}"
        outfile = f"{out_r20m_dir}/{filename}"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            continue

        # tmp covert jp2 to tif
        if not file_util.exists(infile) and const.STR_SCL in filename:
            infile = f"{in_safe_dir}/GRANULE/{subdir}/IMG_DATA/R{R20M}/{prefix}_{const.STR_SCL}_{R20M}.jp2"
            if not file_util.exists(infile):
                logger.error(f"safe_dir: {in_safe_dir}, scl_20m tif and jp2 not exists, skip.")
                continue
            else:
                logger.warning(f"scl_20m tif not exists, try jp2: {infile}")
                gdal_func.convert_to_tif(infile, outfile, with_overwrite)
        else:
            shutil.copyfile(infile, outfile)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE, NBAR and QA")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of SAFE directory")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do(indir, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe nbar_qa starting...")
        main()
        logger.info("one_safe nbar_qa done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)

