#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#



import argparse
import itertools
import logging
import sys
from datetime import datetime
from typing import List

from awards.basic_process import validate_tiff
from awards.common import const
from awards.common.const import Sensor
from awards.hls.entity import HlsDir
from awards.util import file_util
from awards.util.rs_file_util import HlsDirUtil

logger = logging.getLogger(__name__)


def validate_one_dir(indir, flag_dir=None, sensor: Sensor = None, bands=None):
    invalid_list = []
    if flag_dir is None:
        flag_dir = indir
        file_util.mkdir(flag_dir)

    # find flags
    flags = file_util.list_files(flag_dir, const.SUFFIX_SRC_VALID_SUCCESS, recursive=False)
    if len(flags) > 0:
        logger.warning(f"found flag: {flags}, skip.")
        return invalid_list

    prefix = file_util.get_filename_in_path(indir)
    if sensor is None:
        sensor = HlsDir.determine_sensor(indir)

    if bands is None or len(bands) == 0:
        bands = HlsDir.determine_bands(sensor)

    logger.info(f"validate, sensor: {sensor}, bands: {bands}")
    files = []
    for band in bands:
        infile = f"{indir}/{prefix}.{band}.tif"
        files.append(infile)
    files.append(f"{indir}/{prefix}.Fmask.tif")

    for infile in files:
        is_valid = validate_tiff.do(infile)
        if not is_valid:
            invalid_list.append(infile)

    # find flags
    if len(invalid_list) == 0:
        logger.info("summary, all valid, indir: %s, create a flag in flag_dir: %s" % (indir, flag_dir))
        file_util.touch_file_with_timestamp(flag_dir, const.SUFFIX_SRC_VALID_SUCCESS)

    return invalid_list


def do_parallel(base_indir, base_outdir, sensors: List[Sensor], year, tile, months):
    # /mnt/HLS/ + L30/2021/21/K/W/P/HLS.L30.T21KWP.2021004T134141.v2.0/HLS.L30.T21KWP.2021004T134141.v2.0.B01.tif
    # find all dirs for MPI execution
    hls_dirs = []
    for sensor in sensors:
        bands = HlsDir.determine_bands(sensor)
        subpath = HlsDirUtil.build_path(sensor.name, year, tile)
        indir = f"{base_indir}/{subpath}"
        subdirs = file_util.list_dirs(indir, suffix="v2.0")
        tgt_dirs = []
        # get dirs of months
        for month in months:
            dir_in_month = HlsDirUtil.list_by_month(subdirs, year, month)
            tgt_dirs.append(dir_in_month)
        all_tgt_dirs = list(itertools.chain.from_iterable(tgt_dirs))
        if len(all_tgt_dirs) == 0:
            logger.warning(f"no subdirs found indir ({indir}), year: {year}, tile: {tile}, months: {months}")
            continue

        for a_dir in all_tgt_dirs:
            a_dirname = file_util.get_filename_in_path(a_dir)
            outdir = f"{base_outdir}/{subpath}/{a_dirname}"
            hls_dirs.append(HlsDir(path=a_dir, dir_name=a_dirname, sensor=sensor, bands=bands, outpath=outdir))

    cnt = len(hls_dirs)
    i = 0
    tmp_invalid_list = []
    for hls_dir in hls_dirs:
        i += 1
        sensor = hls_dir.sensor
        indir = hls_dir.path
        bands = hls_dir.bands
        outdir = hls_dir.outpath
        logger.info("%s/%s, %s" % (i, cnt, indir))
        tmp = validate_one_dir(indir, flag_dir=outdir, sensor=sensor, bands=bands)
        tmp_invalid_list.append(tmp)

    invalid_list = list(itertools.chain.from_iterable(tmp_invalid_list))

    # find flags
    cnt = len(invalid_list)
    if cnt > 0:
        for file in invalid_list:
            logger.error("summary, invalid tiff: %s" % file)
        logger.error(f"summary, invalid tiff cnt: {cnt}")
    else:
        logger.info("summary, all valid in all dirs")


def main():
    parser = argparse.ArgumentParser(description="validate by dirs")
    parser.add_argument('-i',
                        '--base_indir',
                        help='base input dir',
                        required=True)
    parser.add_argument('-o',
                        '--base_outdir',
                        help='base output dir',
                        required=True)
    parser.add_argument("-s",
                        "--sensors",
                        nargs='+',
                        required=False,
                        help="sensor type to process, should be one of [L30, S30], default: all")
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="which year to process, eg: 2021")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="UMT tile, eg: 21KWP")
    parser.add_argument('-m',
                        '--months',
                        nargs='+',
                        type=int,
                        help='months_list, default: all',
                        required=False)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    base_indir = args.base_indir
    base_outdir = args.base_outdir
    sensors = args.sensors
    year = args.year
    tile = args.tile
    months = args.months

    if sensors is None or len(sensors) == 0:
        sensors = const.HLS_SENSORS
    if months is None or len(months) == 0:
        months = const.ALL_MONTHS

    do_parallel(base_indir, base_outdir, sensors, year, tile, months)


if __name__ == '__main__':
    try:
        logger.info("validate_each_tile starting...")
        begin_time = datetime.now()
        main()
        logger.info("validate_each_tile all done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
