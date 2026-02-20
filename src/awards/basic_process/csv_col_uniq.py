#!/usr/bin/env python
# coding: utf-8



import argparse
import logging

import pandas as pd

from awards.util import data_util

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="merge csv into one file")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input csv")
    parser.add_argument("-c",
                        "--column",
                        required=True,
                        help="column of input csv to count uniquely")
    args = parser.parse_args()
    infile = args.infile
    column = args.column

    df = pd.read_csv(infile)
    data_util.stat_uniq(df[column])


if __name__ == "__main__":
    logger.info("csv_col_uniq start...")
    try:
        main()
    except Exception as e:
        logger.exception(e)
        import sys
        sys.exit(-1)
    logger.info("csv_col_uniq done...")

