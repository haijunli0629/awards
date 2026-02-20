#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/12/05 15:46
#
#

import argparse
import logging
import os
import sys
from datetime import datetime

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from awards.rf.core.basic import COL_TGT
from awards.util import file_util

logger = logging.getLogger(__name__)


# stratification bins
BINS = [0, 0.2, 0.5, 1.0]
LABELS = ["low", "medium", "high"]


def do(infile, outdir, k_folds):
    # -------- load data --------
    print(f"read csv: {infile}")
    df = pd.read_csv(infile)

    # -------- assign bins for stratification --------
    df["target_group"] = pd.cut(
        df[COL_TGT],
        bins=BINS,
        labels=LABELS,
        include_lowest=True
    )

    # check for missing bins
    assert df["target_group"].isna().sum() == 0, "Some values do not fall within bin ranges!"

    # -------- create output folder --------
    os.makedirs(outdir, exist_ok=True)

    filename = file_util.get_filename_in_path(infile)
    prefix = file_util.get_filename_without_extension(filename)

    # -------- stratified k-fold split --------
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)

    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["target_group"]), start=1):
        fold_df = df.iloc[val_idx].drop(columns=["target_group"])
        out_path = f"{outdir}/${prefix}.p{fold_idx}.csv"
        fold_df.to_csv(out_path, index=False)
        logger.info(f"Saved: {out_path}")

    logger.info("Done — 10 stratified folds written into", outdir)


def main():
    parser = argparse.ArgumentParser(description="train model, save model/metrics")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir for model and csv files")
    parser.add_argument("-k",
                        "--k_folds",
                        type=int,
                        help="k folds")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.info("Args: %s" % vars(args))
    infile = args.infile
    outdir = args.outdir
    k_folds = args.k_folds

    do(infile, outdir, k_folds)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("csv_split_folds model start...")
        main()
        logger.info("csv_split_folds model done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)