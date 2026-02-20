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


def do(tile, diff_file, end_intv, outdir, with_overwrite):
    arr = gdal_func.readFile2Arr1d(diff_file)
    unique, counts = np.unique(arr, return_counts=True)
    cnt_dict = dict(zip(unique, counts))

    # List of specific target values to count
    # target_values = [0, 1, 2, 10, 11, 12, 20, 21, 22]

    cnt_total = len(arr)
    cnt_00 = cnt_dict.get(0, 0)
    cnt_01 = cnt_dict.get(1, 0)
    cnt_02 = cnt_dict.get(2, 0)
    cnt_10 = cnt_dict.get(10, 0)
    cnt_11 = cnt_dict.get(11, 0)
    cnt_12 = cnt_dict.get(12, 0)
    cnt_20 = cnt_dict.get(20, 0)
    cnt_21 = cnt_dict.get(21, 0)
    cnt_22 = cnt_dict.get(22, 0)

    fill_val = -999  # can change this anytime

    # Overall accuracy
    oa = cnt_total and (cnt_00 + cnt_11 + cnt_22) / cnt_total or fill_val

    # Corn precision and recall
    corn_pa_den = cnt_10 + cnt_11 + cnt_12
    corn_ua_den = cnt_01 + cnt_11 + cnt_21

    corn_pa = corn_pa_den and cnt_11 / corn_pa_den or fill_val
    corn_ua = corn_ua_den and cnt_11 / corn_ua_den or fill_val

    corn_f1_den = corn_pa + corn_ua
    corn_f1 = corn_f1_den and 2 * corn_pa * corn_ua / corn_f1_den or fill_val

    # Soy precision and recall
    soy_pa_den = cnt_20 + cnt_22 + cnt_21
    soy_ua_den = cnt_02 + cnt_22 + cnt_12

    soy_pa = soy_pa_den and cnt_22 / soy_pa_den or fill_val
    soy_ua = soy_ua_den and cnt_22 / soy_ua_den or fill_val

    soy_f1_den = soy_pa + soy_ua
    soy_f1 = soy_f1_den and 2 * soy_pa * soy_ua / soy_f1_den or fill_val

    out_dict = {}
    out_dict['cnt_total'] = cnt_total

    out_dict['cnt_00'] = cnt_00
    out_dict['cnt_01'] = cnt_01
    out_dict['cnt_02'] = cnt_02
    out_dict['cnt_10'] = cnt_10
    out_dict['cnt_11'] = cnt_11
    out_dict['cnt_12'] = cnt_12
    out_dict['cnt_20'] = cnt_20
    out_dict['cnt_21'] = cnt_21
    out_dict['cnt_22'] = cnt_22

    out_dict['oa'] = oa
    out_dict['corn_pa'] = corn_pa
    out_dict['corn_ua'] = corn_ua
    out_dict['corn_f1'] = corn_f1
    out_dict['soy_pa'] = soy_pa
    out_dict['soy_ua'] = soy_ua
    out_dict['soy_f1'] = soy_f1

    out_df = pd.DataFrame([out_dict])
    out_df.insert(0, 'cnty_id', tile)
    out_df.insert(1, 'end_intv', end_intv)

    out_csv = f"{outdir}/{tile}.stat.end_intv.{end_intv}.csv"
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"outfile exist: {out_csv}, skip")
    else:
        out_df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.6f')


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
    parser.add_argument("-res",
                        "--out_resolution",
                        required=True,
                        type=float,
                        help="output resolution")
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
    out_resolution = args.out_resolution
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do(tile, diff_file, out_resolution, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("diff_ref_pred_zonal_stat starting...")
        begin_time = datetime.now()
        main()

        logger.info("diff_ref_pred_zonal_stat all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
