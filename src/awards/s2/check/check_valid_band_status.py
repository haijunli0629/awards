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

from awards.basic_process import validate_tiff
from awards.common import const
from awards.composite.core.strategy import CompositeRule
from awards.util import args_util, comp_util, file_util

logger = logging.getLogger(__name__)


def _exist_and_validate_tif(infile):
    if not file_util.exists(infile):
        logger.error("tgt file not exist: %s" % infile)
        return False
    is_valid = validate_tiff.do(infile)
    if not is_valid:
        logger.error("tgt file is invalid: %s" % infile)
    return is_valid


def do(indir, tile, resolution, frequency, year, months, band_list):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    comp_rule = CompositeRule.get_rule(comp_freq).name

    if band_list is None or len(band_list) == 0:
        band_list = const.S2_SR_LIST

    is_success = True
    for month in months:
        for band in band_list:
            # 10SGE.CF_1_Month.10m.2019.04.B02.tif
            infile = "%s/%s.%s.%s.%s.%02d.%s.tif" % (indir, tile, comp_rule, resolution, year, month, band)
            is_success &= _exist_and_validate_tif(infile)

        infile = "%s/%s.%s.%s.%s.%02d.%s.tif" % (indir, tile, comp_rule, resolution, year, month, const.STR_META_DOY)
        is_success &= _exist_and_validate_tif(infile)

    if not is_success:
        flags = file_util.list_files(indir, const.SUFFIX_VALID_BAND_SUCCESS, recursive=False)
        logger.error("unfinished, tile: %s, remove flags if exist: %s" % (tile, flags))
        for flag in flags:
            file_util.rmdir(flag)
    else:
        flag = file_util.touch_newest_flag(indir, const.SUFFIX_VALID_BAND_SUCCESS)
        logger.info("tile: %s, composite band and valid, create flags: %s" % (tile, flag))


def main():
    parser = argparse.ArgumentParser(description="check if utm tiles composite is done")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument('-t',
                        '--tile',
                        help='s2 tile',
                        required=True)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-y',
                        '--year',
                        help="composite year",
                        required=True)
    parser.add_argument("-m",
                        "--months",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target months")
    args_util.add_arg_for_band_list(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    tile = args.tile
    resolution = args.resolution
    band_list = args.band_list
    frequency = args.frequency
    year = args.year
    months = args.months

    do(indir, tile, resolution, frequency, year, months, band_list)


if __name__ == '__main__':
    try:
        logger.info("check_valid_band_status starting...")
        begin_time = datetime.now()
        main()
        logger.info("check_valid_band_status all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)

