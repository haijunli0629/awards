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

import pandas as pd

from awards.common.const import Satellite
from awards.composite.core.strategy import CompositeFrequency
from awards.util import file_util
from awards.util.rs_file_util import DirUtil

logger = logging.getLogger(__name__)


def parse_intvs(x):
    if pd.isna(x) or x == "":
        return []
    return [int(v) for v in str(x).split(",")]


def do(indir, csv, year):
    dir_util = DirUtil(Satellite.S2)
    df = pd.read_csv(csv)
    df["dif_intvs_arr"] = df["dif_intvs"].apply(parse_intvs)
    for _, row in df.iterrows():
        tile = row['deg']
        intvs = row['dif_intvs_arr']

        tile_indir = f"{indir}/{tile}"
        granule_dirs = file_util.list_dirs(tile_indir, suffix=".SAFE", recursive=False)
        for intv in intvs:
            cur_granules = dir_util.list_by_comp_freq(granule_dirs, CompositeFrequency.CF_10_Day, year, int(intv))
            for g in cur_granules:
                file_util.rmdir(g)


def main():
    parser = argparse.ArgumentParser(description="MPI: sieve for binary tiff")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="indir of degree tiles")
    parser.add_argument("-c",
                        "--csv",
                        required=True,
                        help="config csv file")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        help="year")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    csv = args.csv
    year = args.year

    do(indir, csv, year)


if __name__ == '__main__':
    try:
        logger.info("rm_safe_intvs starting...")
        begin_time = datetime.now()
        main()

        logger.info("rm_safe_intvs all done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        exit(-1)
