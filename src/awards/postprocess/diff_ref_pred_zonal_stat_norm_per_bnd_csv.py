#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from awards.common import gdal_func
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0

"""
generate the difference between reference and prediction
reference code:
    - corn: 1
    - soy: 2
    - other: 0
    - nodata: 255
prediction code:
    - corn: 1
    - soy: 2
    - other: 0
    - nodata: 255
    
Note: replace 255 with 0 for both refrence and prediction images
result code in byte (the first digit is the reference code):
    it is actually the combination of ref/pred code

    - 00 (both other)
    - 01 (Ref: other, Pred: corn), corn commission caused by others
    - 02 (Ref: other, Pred: soy), soy commission caused by others
    - 10 (Ref: corn, Pred: other), corn omission
    - 11 (both corn)
    - 12 (Ref: corn, Pred: soy), corn commission caused by soy
    - 20 (Ref: soy, Pred: other), soy omission
    - 21 (Ref: soy, Pred: corn), soy commission caused by corn
    - 22 (both soy)
"""

COL_REF = "ref"
COL_PRED = "pred"
COL_DIFF = "diff"


def do(bnd_name, diff_file, outdir, with_overwrite):
    arr = gdal_func.readFile2Arr1d(diff_file)
    # List of specific target values to count
    target_values = [0, 1, 2, 10, 11, 12, 20, 21, 22]

    value_counts = pd.Series(arr).value_counts().reindex(target_values, fill_value=0)
    # Store the counts directly
    val_dict = value_counts.to_dict()
    # Convert the dictionary to a DataFrame
    # cnt_df = pd.DataFrame.from_dict(val_dict, orient='index').fillna(0)
    cnt_df = pd.DataFrame({k: [v] for k, v in val_dict.items()})
    out_csv = f"{outdir}/{bnd_name}.stat.csv"
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"outfile exist: {out_csv}, skip")
        return

    # calculate the commission/omissions
    cnt_df['sum'] = cnt_df.sum(axis=1)
    # ref corn & soy fraction: (corn + soy) / sum
    cnt_df['ref_crop_frac'] = (cnt_df[10] + cnt_df[11] + cnt_df[12] + cnt_df[20] + cnt_df[21] + cnt_df[22]) / (cnt_df['sum'])
    # corn: (map - ref) / ref
    cnt_df['corn_map'] = cnt_df[1] + cnt_df[11] + cnt_df[21]
    cnt_df['corn_ref'] = (cnt_df[10] + cnt_df[11] + cnt_df[12])
    cnt_df['corn_diff_per'] = (cnt_df['corn_map'] - cnt_df['corn_ref']) / cnt_df['corn_ref']
    # soy: (map - ref) / ref
    cnt_df['soy_map'] = cnt_df[2] + cnt_df[12] + cnt_df[22]
    cnt_df['soy_ref'] = cnt_df[20] + cnt_df[21] + cnt_df[22]
    cnt_df['soy_diff_per'] = (cnt_df['soy_map'] - cnt_df['soy_ref']) / cnt_df['soy_ref']

    cats = ['ref_crop_frac', 'corn_diff_per', 'soy_diff_per']

    for cat in cats:
        cnt_df[cat] = cnt_df[cat].replace([np.inf, -np.inf], np.nan).fillna(0).values

    cnt_df.insert(0, 'bnd_id', bnd_name)
    cnt_df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.6f')


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="tile")
    parser.add_argument("-f",
                        "--diff_file",
                        required=True,
                        help="prediction file")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    tile = args.tile
    diff_file = args.diff_file
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do(tile, diff_file, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("diff_ref_pred_zonal_stat_norm_per_bnd_csv starting...")
        begin_time = datetime.now()
        main()

        logger.info("diff_ref_pred_zonal_stat_norm_per_bnd_csv all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
