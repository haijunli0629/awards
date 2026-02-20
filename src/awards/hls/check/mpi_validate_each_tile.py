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

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.basic_process import mpi_validate_tiff_by_filelist
from awards.common import const
from awards.common.const import Sensor
from awards.hls.entity import HlsDir
from awards.util import file_util, mpi_util
from awards.util.rs_file_util import HlsDirUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(hls_dirs: List[HlsDir]):
    cnt = len(hls_dirs)
    i = 0
    files = []
    for hls_dir in hls_dirs:
        i += 1
        sensor = hls_dir.sensor
        indir = hls_dir.path
        bands = hls_dir.bands
        logger.info("rank: %s, %s/%s, %s" % (rank, i, cnt, indir))
        # validate_one_dir.do(indir, sensor=sensor, bands=bands)

        prefix = file_util.get_filename_in_path(indir)
        if sensor is None:
            sensor = HlsDir.determine_sensor(indir)

        if bands is None or len(bands) == 0:
            bands = HlsDir.determine_bands(sensor)

        logger.info(f"get files, sensor: {sensor}, bands: {bands}")
        for band in bands:
            infile = f"{indir}/{prefix}.{band}.tif"
            files.append(infile)

    mpi_validate_tiff_by_filelist.run_batch(files=files)


def do_parallel(base_indir, sensors: List[Sensor], year, tile, months):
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
            hls_dirs.append(HlsDir(path=a_dir, dir_name=a_dirname, sensor=sensor, bands=bands, outpath=None))

    total_cnt = len(hls_dirs)  # number of batches
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(hls_dirs)[batch_idx_in_rank]
    run_batch(cur_dirs)


def main():
    parser = argparse.ArgumentParser(description="MPI preprocess by dirs")
    parser.add_argument('-i',
                        '--base_indir',
                        help='base input dir',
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
    sensors = args.sensors
    year = args.year
    tile = args.tile
    months = args.months

    if sensors is None or len(sensors) == 0:
        sensors = const.HLS_SENSORS
    if months is None or len(months) == 0:
        months = const.ALL_MONTHS

    do_parallel(base_indir, sensors, year, tile, months)


if __name__ == '__main__':
    try:
        logger.info("mpi_validate_each_tile starting...")
        begin_time = datetime.now()
        main()
        logger.info("mpi_validate_each_tile all done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort()
        exit(-1)
