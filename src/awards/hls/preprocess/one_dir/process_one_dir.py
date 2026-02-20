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
import tempfile
from datetime import datetime

from awards.basic_process import band_math_range
from awards.common import const
from awards.common.const import Sensor
from awards.common.gdal_func import ImgBasicInfo
from awards.hls.entity import HlsDir
from awards.hls.preprocess.one_dir import qa
from awards.s2.preprocess.core import apply_mask
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)


def do(indir, outdir, sensor: Sensor = None, bands=None, with_overwrite=False, with_range_limit=True,
       ignore_flag=False):
    logger.info(f"ignore_flag: {ignore_flag}, process indir: {indir}, outdir: {outdir}")
    file_util.mkdir(outdir)

    if not with_overwrite:
        flags = file_util.list_files(outdir, const.SUFFIX_PROCESS_ALL_SUCCESS, recursive=False)
        if len(flags) > 0 and not ignore_flag:
            flagfile = flags[-1]
            logger.warning("already processed, indir: %s, latest flag: %s, skip." % (indir, flagfile))
            return

    # generate mask from QA
    prefix = file_util.get_filename_in_path(indir)
    infile = f"{indir}/{prefix}.{const.STR_FMASK}.tif"
    mskfile = f"{outdir}/{prefix}.{const.STR_CLD_MSK}.tif"
    logger.info(f"generate msk: {mskfile}")
    qa.gen_cloud_mask(infile, mskfile, with_overwrite)

    qafile = f"{outdir}/{prefix}.{const.STR_QA}.tif"
    qa.gen_qa_layer(infile, qafile, with_overwrite)

    if sensor is None:
        sensor = HlsDir.determine_sensor(indir)

    if bands is None or len(bands) == 0:
        bands = HlsDir.determine_bands(sensor)

    logger.info(f"apply msk, sensor: {sensor}, bands: {bands}, with_range_limit: {with_range_limit}")
    success = True
    for band in bands:
        infile = f"{indir}/{prefix}.{band}.tif"
        outfile = f"{outdir}/{prefix}.{band}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"band outfile ({outfile}) exists, skip...")
            continue
        try:
            with tempfile.NamedTemporaryFile(prefix="%s%s.Valid." % (const.PREFIX_TMP, f"{prefix}.{band}"),
                                             suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
                tmp_valid_file = fp.name
                if with_range_limit:
                    info = ImgBasicInfo(infile)
                    logger.debug("band_math_range (%s)..." % band)
                    band_math_range.do(infile, tmp_valid_file, dtype=info.gdal_dtype_name, nodata=info.nodata)
                    infile = tmp_valid_file  # reassign the tmp_valid_file as infile for masking

                apply_mask.do(infile, mskfile, outfile, dtype=info.gdal_dtype_name,
                              nodata=const.HLS_NO_DATA, with_overwrite=with_overwrite)
        except Exception as exp:
            success = False
            logger.exception(f"exception for indir: {indir}, band: {band}, exp: {exp}")

    if success:
        flag_file = file_util.touch_newest_flag(outdir, const.SUFFIX_PROCESS_ALL_SUCCESS)
        logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one dir")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-s",
                        "--sensor",
                        required=False,
                        help="sensor, [L30, S30]")
    parser.add_argument("--ignore-flag",
                        dest="ignore_flag",
                        action='store_true',
                        help="whether to ignore previous success flag, which is useful when only add new processed "
                             "files, e.g., add additional QA layer")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    sensor = args.sensor
    with_overwrite = args.with_overwrite
    ignore_flag = args.ignore_flag

    do(indir, outdir, sensor, bands=None, with_overwrite=with_overwrite, ignore_flag=ignore_flag)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("process_one_dir starting...")
        main()
        logger.info("process_one_dir done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
