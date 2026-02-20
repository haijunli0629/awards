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
                                 effective_bnd_ids, class_ids=None, stratum_ids=None,
                                 df_prob_thres=None, with_max_prob_in_stra=False):
    if stratum_ids is None:
        stratum_ids = STRATUM_IDS
    if class_ids is None:
        class_ids = CLASS_IDS
    logger.info("core_prob_to_class_with_mask, effective_bnd_ids: %s, class_ids: %s, stratum_ids: %s" %
                (effective_bnd_ids, class_ids, stratum_ids))
    df = pd.DataFrame()
    df[COL_PROB] = arr
    df[COL_CLZ_MASK] = arr_clz_mask
    df[COL_BND_MASK] = arr_bnd_mask
    df[COL_STRA_MASK] = arr_stra_mask
    df[COL_CLASS_ID] = arr_clz_mask  # initial class ids, copy from mask


    # dataframe of effective boundary IDs
    # 2021 & 2020 & 2019, the probability thresholds are applied to US & CAN both, although the threshold are derived
    # only by using strata blocks in US
    df_eff = df[df[COL_BND_MASK].isin(effective_bnd_ids)]
    logger.info(f"df_effective with prob thresholds in bnd_ids, rows: {len(df_eff)}")
    for clz_id in class_ids:
        probs_list = []
        for stra_id in stratum_ids:
            tgt_row = df_prob_thres[(df_prob_thres['year'] == year) &
                                    (df_prob_thres[COL_CLZ_MASK] == clz_id) &
                                    (df_prob_thres[COL_STRA_MASK] == stra_id)]
            prob = tgt_row['prob'].values[0]
            probs_list.append(prob)
            # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
            tmp_df = df_eff[(df_eff[COL_CLZ_MASK] == clz_id) &
                            (df_eff[COL_STRA_MASK] == stra_id) &
                            (df_eff[COL_PROB] < prob)]
            tmp_index = tmp_df.index
            logger.info(f"core_prob_to_class_with_mask in strata, class_id: {clz_id}, stratum: {stra_id}, "
                        f"prob: {prob}, rows: {len(tmp_index)}")
            df.loc[tmp_index, COL_CLASS_ID] = OTHER_CLASS_ID

        if with_max_prob_in_stra:
            prob_for_non_stra = max(probs_list)
        else:
            prob_for_non_stra = DEFAULT_PROB_THRESHOLD

        # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
        tmp_df = df_eff[(df_eff[COL_CLZ_MASK] == clz_id) &
                        ~(df_eff[COL_STRA_MASK].isin(stratum_ids)) &
                        (df_eff[COL_PROB] < prob_for_non_stra)]
        tmp_index = tmp_df.index
        logger.info(f"core_prob_to_class_with_mask non-strata, with_max_prob_in_stra: {with_max_prob_in_stra}, "
                    f"class_id: {clz_id}, prob: {prob_for_non_stra}, rows: {len(tmp_index)}")
        df.loc[tmp_index, COL_CLASS_ID] = OTHER_CLASS_ID

    # dataframe of other boundary ids (mainly CAN states), using the default threshold of 0.5 for all classes
    # df_other = df[~df[COL_BND_MASK].isin(effective_bnd_ids)]
    # logger.info(f"df_other with default prob: {DEFAULT_PROB_THRESHOLD}, rows: {len(df_other)}")
    # # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
    # tmp_neg_df = df_other[df_other[COL_PROB] < DEFAULT_PROB_THRESHOLD]
    # tmp_neg_index = tmp_neg_df.index
    # df.loc[tmp_neg_index, COL_CLASS_ID] = OTHER_CLASS_ID

    # dataframe of other boundary ids (mainly CAN states), change class id as 0 directly
    df_other = df[~df[COL_BND_MASK].isin(effective_bnd_ids)]
    logger.info(f"df_other, assign class as others directly, rows: {len(df_other)}")
    df.loc[df_other.index, COL_CLASS_ID] = OTHER_CLASS_ID
    return df[COL_CLASS_ID].to_numpy()


def do(year, infile, clz_maskfile, bnd_maskfile, stra_maskfile, outfile, effective_bnd_ids, class_ids, stratum_ids,
       prob_thres_csv, with_overwrite=False, with_max_prob_in_stra=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr = gdal_func.readFile2Arr1d(infile)
    arr_clz_mask = gdal_func.readFile2Arr1d(clz_maskfile)
    arr_bnd_mask = gdal_func.readFile2Arr1d(bnd_maskfile)
    arr_stra_mask = gdal_func.readFile2Arr1d(stra_maskfile)
    df_prob_thres = pd.read_csv(prob_thres_csv)
    arr_classes = core_prob_to_class_with_mask(year, arr, arr_clz_mask, arr_bnd_mask, arr_stra_mask, effective_bnd_ids,
                                               class_ids, stratum_ids, df_prob_thres, with_max_prob_in_stra)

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
    parser.add_argument("-prob_thres_csv",
                        "--prob_thres_csv",
                        required=True,
                        help="probabilith thresholds csv file")
    parser.add_argument("-effective_bnd_ids",
                        "--effective_bnd_ids",
                        type=int,
                        nargs='+',
                        required=True,
                        help="effective boundary ids to apply the thresholds, for other boundary IDs, the default "
                             "threshold of 0.5 will be used (for example, CAN states in 2019/2020)")
    parser.add_argument("-class_ids",
                        "--class_ids",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target classes ids list, default: [1, 2] for maize and soy")
    parser.add_argument("-stratum_ids",
                        "--stratum_ids",
                        type=int,
                        nargs='+',
                        required=False,
                        help="target stratum ids list, default: [1, 2, 3] for H/M/L strata")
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
    prob_thres_csv = args.prob_thres_csv
    class_ids = args.class_ids
    stratum_ids = args.stratum_ids
    effective_bnd_ids = args.effective_bnd_ids
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    with_max_prob_in_stra = args.with_max_prob_in_stra

    if class_ids is None:
        class_ids = CLASS_IDS
    if stratum_ids is None:
        stratum_ids = STRATUM_IDS

    do(year, infile, class_mask, boundary_mask, stratum_mask, outfile, effective_bnd_ids, class_ids, stratum_ids,
       prob_thres_csv, with_overwrite, with_max_prob_in_stra)


if __name__ == '__main__':
    try:
        logger.info("prob_to_class_with_clz_bnd_stra_masks starting...")
        begin_time = datetime.now()
        main()

        logger.info("prob_to_class_with_clz_bnd_stra_masks all done. running_time: %s" % (datetime.now() - begin_time))

    except Exception as e:
        logger.exception(e)
        exit(-1)
