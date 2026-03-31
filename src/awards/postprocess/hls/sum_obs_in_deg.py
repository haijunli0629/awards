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
from datetime import datetime

import numpy as np
import pandas as pd

from awards.common import const, gdal_func
from awards.composite.core.strategy import FREQUENCY_DICT, Composite, CompositeInterval
from awards.util import args_util, comp_util, file_util, nb_util

logger = logging.getLogger(__name__)


def sum_band(infiles, nodata, outfile):
    df = pd.DataFrame()
    i = 0
    cnt = len(infiles)
    for f in infiles:
        logger.info(f"read file {i+1}/{cnt}: {f}")
        df[i] = gdal_func.readFile2Arr1d(f)
        i += 1
    df = nb_util.replace_df(df, nodata, np.nan)
    df['sum'] = df.sum(axis=1)
    # df_tmp = df.head(300)
    f = infiles[0]
    gdal_func.writeArr2TifWithRefFile(f, outfile, df['sum'].values)


def do(indir, deg_tile, band_list, nodata, frequency, outdir, start_year_nth, end_year_nth, with_overwrite=False):
    comp_freq = FREQUENCY_DICT[frequency]
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % frequency, const.COMPOSITE_FREQUENCY_USAGE)

    composite = Composite(comp_freq, invalid_data=[nodata])
    rule = composite.freq.name

    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_comp_intv = CompositeInterval(start_year, start_nth, comp_freq)
    end_comp_intv = CompositeInterval(end_year, end_nth, comp_freq)

    comp_intervals = comp_util.get_comp_intervals(start_comp_intv, end_comp_intv)
    prefix = "HLS.C30"
    for band in band_list:
        band_files = []
        outfile = f"{outdir}/{deg_tile}/{rule}/{prefix}.{deg_tile}.{rule}.{start_year_nth}-{end_year_nth}.{band}.Sum.tif"
        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exist: {outfile}, skip")
            continue
        for intv in comp_intervals:
            year = intv.year
            nth = intv.nth
            # /gpfs/glad1/Haijun/data/HLS.out/C30.valid.obs.deg/2023/S24W056/CF_1_Week/HLS.C30.S24W056.CF_1_Week.2023.39.ValidObs.tif
            infile = f"{indir}/{year}/{deg_tile}/{rule}/{prefix}.{deg_tile}.{rule}.{year}.{nth:02d}.{band}.tif"
            if not file_util.exists(infile):
                raise ValueError(f"infile not exist: {infile}")
            band_files.append(infile)

        logger.info(f"sum_band: {band}, outfile: {outfile}")
        sum_band(band_files, nodata, outfile)


def main():
    parser = argparse.ArgumentParser(description="sum up obs in degree tiles")
    parser.add_argument('-i',
                        '--indir',
                        help='base input dir without the year number as subdir, e.g., C30.med.geo.deg',
                        required=True)
    parser.add_argument("-t",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument('-nd',
                        '--nodata',
                        nargs='+',
                        type=int,
                        help='nodata',
                        required=False)
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-start_year_nth',
                        '--start_year_nth',
                        required=True,
                        help="the start year and nth of frequency to composite, e.g., 2021.27")
    parser.add_argument('-end_year_nth',
                        '--end_year_nth',
                        required=True,
                        help="the end year and nth of frequency to composite, e.g., 2022.27")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir without the year number as subdir, e.g., C30.med.geo.deg.fill")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_str_list(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    deg_tile = args.deg_tile
    band_str_list = args.band_str_list
    nodata = args.nodata
    start_year_nth = args.start_year_nth
    end_year_nth = args.end_year_nth
    frequency = args.frequency
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    if band_str_list is None:
        raise ValueError(f"band_str_list should be in [{const.STR_ALL_OBS}, {const.STR_VALID_OBS}], "
                         f"band_str_list: {band_str_list}")
    if nodata is None:
        nodata = const.UInt8_NoData

    do(indir, deg_tile, band_str_list, nodata, frequency, outdir, start_year_nth, end_year_nth, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("sum_obs_in_deg starting...")
        begin_time = datetime.now()
        main()

        logger.info("sum_obs_in_deg all done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        exit(-1)
