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
import warnings
from datetime import datetime

import numba as nb

from awards.common import const, gdal_func
from awards.common.const import Sensor
from awards.common.gdal_func import ImgBasicInfo
from awards.hls.entity import HlsDir
from awards.hls.preprocess import qa
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


@nb.jit(nopython=True, parallel=True)
def _fmask_to_cldmsk_qa(arr_fmask, cloudy_vals=None, clear_vals=None, great_clear_vals=None, clear_ha_vals=None):
    out_arr_cldmsk = arr_fmask.copy()
    out_arr_qa = arr_fmask.copy()
    cnt = len(out_arr_cldmsk)
    for i in nb.prange(0, cnt):
        if arr_fmask[i] in cloudy_vals:
            out_arr_cldmsk[i] = 1
        if arr_fmask[i] in clear_vals:
            out_arr_cldmsk[i] = 0

        if arr_fmask[i] in cloudy_vals:
            out_arr_qa[i] = const.QA_CLOUD
        if arr_fmask[i] in great_clear_vals:
            out_arr_qa[i] = const.QA_CLEAR
        if arr_fmask[i] in clear_ha_vals:
            out_arr_qa[i] = const.QA_HA
    return out_arr_cldmsk, out_arr_qa


@nb.jit(nopython=True, parallel=True)
def _limit_range(arr, min_val=0, max_val=10000, nodata=const.HLS_NO_DATA):
    out_arr = arr.copy()
    cnt = len(arr)
    for i in nb.prange(0, cnt):
        val = out_arr[i]
        if val < min_val or val > max_val:
            out_arr[i] = nodata
    return out_arr


@nb.jit(nopython=True, parallel=True)
def _apply_msk(arr_band, arr_msk, nodata=const.HLS_NO_DATA):
    out_arr = arr_band.copy()
    cnt = len(arr_band)
    for i in nb.prange(0, cnt):
        msk_val = arr_msk[i]
        if msk_val == 1 or msk_val == const.UInt8_NoData:
            out_arr[i] = nodata
    return out_arr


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
    fmaskfile = f"{indir}/{prefix}.{const.STR_FMASK}.tif"
    mskfile = f"{outdir}/{prefix}.{const.STR_CLD_MSK}.tif"
    qafile = f"{outdir}/{prefix}.{const.STR_QA}.tif"

    logger.info(f"generate msk: {mskfile}, qa: {qafile}")
    arr_fmask = gdal_func.readFile2Arr1d(fmaskfile)
    arr_cldmsk, arr_qa = _fmask_to_cldmsk_qa(arr_fmask, cloudy_vals=qa.Cloudy_Vals, clear_vals=qa.Clear_Vals,
                                             great_clear_vals=qa.GreatClear_Vals, clear_ha_vals=qa.Clear_High_Aerosol_Vals)
    gdal_func.writeArr2TifWithRefFile(reference_file=fmaskfile, outfile=mskfile, arr1d=arr_cldmsk, with_overwrite=with_overwrite)
    gdal_func.writeArr2TifWithRefFile(reference_file=fmaskfile, outfile=qafile, arr1d=arr_qa, with_overwrite=with_overwrite)

    if sensor is None:
        sensor = HlsDir.determine_sensor(indir)

    if bands is None or len(bands) == 0:
        bands = HlsDir.determine_bands(sensor)

    logger.info(f"apply msk, sensor: {sensor}, bands: {bands}, with_range_limit: {with_range_limit}")
    success = True
    for band in bands:
        bandfile = f"{indir}/{prefix}.{band}.tif"
        outfile = f"{outdir}/{prefix}.{band}.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"band outfile ({outfile}) exists, skip...")
            continue

        try:
            info = ImgBasicInfo(bandfile)
            arr_band = gdal_func.readFile2Arr1d(bandfile)
            if with_range_limit:
                # L30 thermal bands (B10/B11 -> Tir1/Tir2) use signed Celsius*100; preserve sub-freezing (< 0 C) values
                thermal_bands = {
                    const.HLS_L30_TIR1,
                    const.HLS_L30_TIR2,
                    const.HLS_SR_TIR1,
                    const.HLS_SR_TIR2,
                }
                min_val = (const.HLS_NO_DATA + 1) if band in thermal_bands else 0
                arr_band = _limit_range(arr_band, min_val=min_val, max_val=10000, nodata=const.HLS_NO_DATA)
            arr_band_valid = _apply_msk(arr_band, arr_msk=arr_cldmsk, nodata=const.HLS_NO_DATA)
            gdal_func.writeArr2TifWithRefFile(reference_file=fmaskfile, outfile=outfile, arr1d=arr_band_valid,
                                              gdal_dtype=info.gdal_dtype, noData=const.HLS_NO_DATA,
                                              with_overwrite=with_overwrite)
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
