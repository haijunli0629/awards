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
from awards.postprocess.core.cal_prob_area_in_tile import COL_BND_MASK, COL_CLASS_ID, COL_CLZ_MASK, COL_PROB
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0
DEFAULT_PROB_THRESHOLD = 50  # scaled by 0.01 -> 0.50


def core_prob_to_class_with_mask(arr, arr_clz_mask, arr_bnd_mask, effective_bnd_ids, class_ids, prob_thresholds):
    logger.info("core_prob_to_class_with_mask, effective_bnd_ids: %s, class_ids: %s, prob_thresholds: %s" %
                (effective_bnd_ids, class_ids, prob_thresholds))
    df = pd.DataFrame()
    df[COL_PROB] = arr
    df[COL_CLZ_MASK] = arr_clz_mask
    df[COL_BND_MASK] = arr_bnd_mask
    df[COL_CLASS_ID] = arr_clz_mask  # initial class ids, copy from mask

    # dataframe of effective boundary IDs
    # 2021, the probability thresholds are applied to US & CAN
    # 2020 & 2019, the probability thresholds are applied to US only
    df_effective = df[df[COL_BND_MASK].isin(effective_bnd_ids)]
    logger.info(f"df_effective with prob thresholds in bnd_ids, rows: {len(df_effective)}")
    cnt = len(class_ids)
    for i in range(0, cnt, 1):
        a_id = class_ids[i]
        prob = prob_thresholds[i]
        logger.info("core_prob_to_class_with_mask, current class_id: %s, current prob: %s" % (a_id, prob))
        # keep the class id where prob >= threshold, change class id as 0 where prob < threshold
        tmp_neg_df = df_effective[(df_effective[COL_CLZ_MASK] == a_id) & (df_effective[COL_PROB] < prob)]
        tmp_neg_index = tmp_neg_df.index
        df.loc[tmp_neg_index, COL_CLASS_ID] = OTHER_CLASS_ID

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


def do(infile, clz_maskfile, bnd_maskfile, outfile, effective_bnd_ids, class_ids, prob_thresholds,
       with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr = gdal_func.readFile2Arr1d(infile)
    arr_clz_mask = gdal_func.readFile2Arr1d(clz_maskfile)
    arr_bnd_mask = gdal_func.readFile2Arr1d(bnd_maskfile)
    arr_classes = core_prob_to_class_with_mask(arr, arr_clz_mask, arr_bnd_mask,
                                               effective_bnd_ids, class_ids, prob_thresholds)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=infile, outfile=outfile, arr1d=arr_classes, noData=255)


def add_parser(description=""):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-m",
                        "--mask",
                        required=True,
                        help="input file of mask")
    parser.add_argument("-class_ids",
                        "--class_ids_list",
                        type=int,
                        nargs='+',
                        required=True,
                        help="target classes ids list in mask and output class file")
    parser.add_argument("-prob_thresholds",
                        "--prob_thresholds_list",
                        type=int,
                        nargs='+',
                        required=True,
                        help="probability threholds list, which must be corresponding with the target classes ids list")
    parser.add_argument("-n",
                        "--no_data_list",
                        type=int,
                        nargs='+',
                        required=False,
                        help="nodata list")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    return parser


def main():
    parser = argparse.ArgumentParser(description="convert probability layer to classes by thresholds with class mask "
                                                 "and boundary mask")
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
                        required=True,
                        help="target classes ids list in mask and output class file")
    parser.add_argument("-prob_thresholds",
                        "--prob_thresholds",
                        type=int,
                        nargs='+',
                        required=True,
                        help="probability threholds list, which must be corresponding with the target classes ids list")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    class_mask = args.class_mask
    boundary_mask = args.boundary_mask
    class_ids = args.class_ids
    prob_thresholds = args.prob_thresholds
    effective_bnd_ids = args.effective_bnd_ids
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    if len(class_ids) != len(prob_thresholds):
        raise ValueError("class_ids (%s) and prob_thresholds (%s) must have same length!"
                         % (class_ids, prob_thresholds))

    do(infile, class_mask, boundary_mask, outfile, effective_bnd_ids, class_ids, prob_thresholds, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("prob_to_class_with_clz_bnd_masks starting...")
        begin_time = datetime.now()
        main()

        logger.info("prob_to_class_with_clz_bnd_masks all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
