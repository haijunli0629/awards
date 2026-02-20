#!/usr/bin/env python
# coding: utf-8
#
# https://geographiclib.sourceforge.io/1.50/python/
#
import argparse
import logging
import sys
from datetime import datetime

import pandas as pd

from awards.common import gdal_func
from awards.postprocess.core.cal_prob_area_in_tile import (
    COL_BND_MASK,
    COL_CLASS_ID,
    COL_CLZ_MASK,
    COL_PROB,
    COL_STRA_MASK,
)
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0
DEFAULT_PROB_THRESHOLD = 50  # scaled by 0.01 -> 0.50
CLASS_IDS = [1, 2]  # corn: 1, soy: 2
STRATUM_IDS = [1, 2, 3]  # H: 1, M: 2, L: 3


def core_prob_to_class_with_mask(year, arr, arr_clz_mask, arr_bnd_mask, arr_stra_mask,
                                 us_bnd_ids, ca_bnd_ids, class_ids=None, us_stratum_ids=None,
                                 df_thres_us=None, df_thres_ca=None, with_max_prob_in_stra=False):
    if us_stratum_ids is None:
        us_stratum_ids = STRATUM_IDS
    if class_ids is None:
        class_ids = CLASS_IDS
    logger.info(f"core_prob_to_class_with_mask, year: {year}, class_ids: {class_ids}, us_stratum_ids: {us_stratum_ids}")
    df = pd.DataFrame()
    df[COL_PROB] = arr
    df[COL_CLZ_MASK] = arr_clz_mask
    df[COL_BND_MASK] = arr_bnd_mask
    df[COL_STRA_MASK] = arr_stra_mask
    df[COL_CLASS_ID] = arr_clz_mask  # initial class ids, copy from mask

    # stratum-specific thresholds for US
    df_us = df[df[COL_BND_MASK].isin(us_bnd_ids)]
    logger.info(f"df_us with prob thresholds in us_bnd_ids, rows: {len(df_us)}")
    for clz_id in class_ids:
        probs_list = []
        for stra_id in us_stratum_ids:
            tgt_row = df_thres_us[(df_thres_us['year'] == year) &
                                  (df_thres_us[COL_CLZ_MASK] == clz_id) &
                                  (df_thres_us[COL_STRA_MASK] == stra_id)]
            prob = tgt_row['prob'].values[0]
            probs_list.append(prob)
            # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
            tmp_df = df_us[(df_us[COL_CLZ_MASK] == clz_id) &
                           (df_us[COL_STRA_MASK] == stra_id) &
                           (df_us[COL_PROB] < prob)]
            tmp_index = tmp_df.index
            logger.info(
                f"df_us in-strata, class_id: {clz_id}, stratum: {stra_id}, prob: {prob}, rows: {len(tmp_index)}")
            df.loc[tmp_index, COL_CLASS_ID] = OTHER_CLASS_ID

        if with_max_prob_in_stra:
            prob_non_stra = max(probs_list)
        else:
            prob_non_stra = DEFAULT_PROB_THRESHOLD

        # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
        tmp_df = df_us[(df_us[COL_CLZ_MASK] == clz_id) &
                       ~(df_us[COL_STRA_MASK].isin(us_stratum_ids)) &
                       (df_us[COL_PROB] < prob_non_stra)]
        tmp_index = tmp_df.index
        logger.info(f"df_us non-strata, with_max_prob_in_stra: {with_max_prob_in_stra}, class_id: {clz_id}, "
                    f"prob: {prob_non_stra}, rows: {len(tmp_index)}")
        df.loc[tmp_index, COL_CLASS_ID] = OTHER_CLASS_ID

    # national thresholds for CAN
    df_ca = df[df[COL_BND_MASK].isin(ca_bnd_ids)]
    logger.info(f"df_ca with prob thresholds in ca_bnd_ids, rows: {len(df_ca)}")
    for clz_id in class_ids:
        tgt_row = df_thres_ca[(df_thres_ca['year'] == year) & (df_thres_ca[COL_CLZ_MASK] == clz_id)]
        prob = tgt_row['prob'].values[0]
        # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
        tmp_df = df_ca[(df_ca[COL_CLZ_MASK] == clz_id) & (df_ca[COL_PROB] < prob)]
        tmp_index = tmp_df.index
        logger.info(f"df_ca, class_id: {clz_id}, prob: {prob}, rows: {len(tmp_index)}")
        df.loc[tmp_index, COL_CLASS_ID] = OTHER_CLASS_ID

    # non-US and non-CAN pixels, change class id as 0 directly
    df_other = df[(~df[COL_BND_MASK].isin(us_bnd_ids)) & (~df[COL_BND_MASK].isin(ca_bnd_ids))]
    logger.info(f"df_other, assign class as others directly, rows: {len(df_other)}")
    df.loc[df_other.index, COL_CLASS_ID] = OTHER_CLASS_ID
    return df[COL_CLASS_ID].to_numpy()


def do(year, infile, clz_maskfile, bnd_maskfile, stra_maskfile, outfile, us_bnd_ids, ca_bnd_ids,
       class_ids, us_stratum_ids, us_prob_thres_csv, ca_prob_thres_csv,
       with_overwrite=False, with_max_prob_in_stra=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr = gdal_func.readFile2Arr1d(infile)
    arr_clz_mask = gdal_func.readFile2Arr1d(clz_maskfile)
    arr_bnd_mask = gdal_func.readFile2Arr1d(bnd_maskfile)
    arr_stra_mask = gdal_func.readFile2Arr1d(stra_maskfile)
    df_thres_us = pd.read_csv(us_prob_thres_csv)
    df_thres_ca = pd.read_csv(ca_prob_thres_csv)
    arr_classes = core_prob_to_class_with_mask(year, arr, arr_clz_mask, arr_bnd_mask, arr_stra_mask,
                                               us_bnd_ids, ca_bnd_ids, class_ids, us_stratum_ids,
                                               df_thres_us, df_thres_ca, with_max_prob_in_stra)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=infile, outfile=outfile, arr1d=arr_classes, noData=255)


def main():
    parser = argparse.ArgumentParser(description="convert probability layer to classes by thresholds with class mask, "
                                                 "boundary mask and stratum mask")
    parser.add_argument("-y",
                        "--year",
                        type=int,
                        required=True,
                        help="which year")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-clz_msk",
                        "--class_mask",
                        required=True,
                        help="input file of class mask")
    parser.add_argument("-bnd_msk",
                        "--boundary_mask",
                        required=True,
                        help="input file of class mask")
    parser.add_argument("-stra_msk",
                        "--stratum_mask",
                        required=True,
                        help="input file of stratum mask")
    parser.add_argument("-us_prob_thres_csv",
                        "--us_prob_thres_csv",
                        required=True,
                        help="probabilith thresholds csv file, for US, stratum-specific")
    parser.add_argument("-ca_prob_thres_csv",
                        "--ca_prob_thres_csv",
                        required=True,
                        help="probabilith thresholds csv file, for Canada, national")
    parser.add_argument("-us_bnd_ids",
                        "--us_bnd_ids",
                        type=int,
                        nargs='+',
                        required=True,
                        help="US boundary ids to apply the thresholds, for other boundary IDs, the default "
                             "threshold of 0.5 will be used")
    parser.add_argument("-ca_bnd_ids",
                        "--ca_bnd_ids",
                        type=int,
                        nargs='+',
                        required=True,
                        help="Canada boundary ids to apply the thresholds, for other boundary IDs, the default "
                             "threshold of 0.5 will be used")
    parser.add_argument("-class_ids",
                        "--class_ids",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target classes ids list, default: [1, 2] for maize and soy")
    parser.add_argument("-us_stratum_ids",
                        "--us_stratum_ids",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target stratum ids list, default: [1, 2, 3] for H/M/L strata for US")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("--with-max-prob-in-stra",
                        dest="with_max_prob_in_stra",
                        action='store_true',
                        help="whether to use maximum prob of strata for non-strata pixels, default is False")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    year = args.year
    infile = args.infile
    class_mask = args.class_mask
    boundary_mask = args.boundary_mask
    stratum_mask = args.stratum_mask
    us_prob_thres_csv = args.us_prob_thres_csv
    ca_prob_thres_csv = args.ca_prob_thres_csv
    class_ids = args.class_ids
    us_stratum_ids = args.us_stratum_ids
    us_bnd_ids = args.us_bnd_ids
    ca_bnd_ids = args.ca_bnd_ids
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    with_max_prob_in_stra = args.with_max_prob_in_stra

    if class_ids is None:
        class_ids = CLASS_IDS
    if us_stratum_ids is None:
        us_stratum_ids = STRATUM_IDS

    do(year, infile, class_mask, boundary_mask, stratum_mask, outfile, us_bnd_ids, ca_bnd_ids,
       class_ids, us_stratum_ids, us_prob_thres_csv, ca_prob_thres_csv, with_overwrite, with_max_prob_in_stra)


if __name__ == '__main__':
    try:
        logger.info("prob_to_class_with_clz_bnd_stra_masks_with_ca starting...")
        begin_time = datetime.now()
        main()

        logger.info(
            "prob_to_class_with_clz_bnd_stra_masks_with_ca all done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        exit(-1)
