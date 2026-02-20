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
from awards.postprocess.core.cal_prob_area_in_tile import COL_CLASS_ID, COL_MASK, COL_PROB
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
OTHER_CLASS_ID = 0


def core_prob_to_class_with_mask(arr, arr_mask, class_ids, prob_thresholds):
    logger.info("core_prob_to_class_with_mask, class_ids: %s, prob_thresholds: %s" % (class_ids, prob_thresholds))
    df = pd.DataFrame()
    df[COL_MASK] = arr_mask
    df[COL_PROB] = arr
    df[COL_CLASS_ID] = arr_mask  # initial class ids, copy from mask
    cnt = len(class_ids)
    for i in range(0, cnt, 1):
        a_id = class_ids[i]
        prob = prob_thresholds[i]
        logger.info("core_prob_to_class_with_mask, current class_id: %s, current prob: %s" % (a_id, prob))
        # keep the class id where prob >= threshold
        # tmp_pos_df = df[(df[COL_MASK] == a_id) & (df[COL_PROB] >= prob)]
        # change class id as 0 where prob < threshold
        tmp_neg_df = df[(df[COL_MASK] == a_id) & (df[COL_PROB] < prob)]
        tmp_neg_index = tmp_neg_df.index
        df.loc[tmp_neg_index, COL_CLASS_ID] = OTHER_CLASS_ID

    return df[COL_CLASS_ID].to_numpy()


def do(infile, maskfile, outfile, class_ids, prob_thresholds, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr_mask = gdal_func.readFile2Arr1d(maskfile)
    arr = gdal_func.readFile2Arr1d(infile)
    arr_classes = core_prob_to_class_with_mask(arr, arr_mask, class_ids, prob_thresholds)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=infile, outfile=outfile, arr1d=arr_classes, noData=255)


def main():
    parser = argparse.ArgumentParser(description="convert probability layer to classes by thresholds with class mask")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-m",
                        "--mask",
                        required=True,
                        help="input file of mask")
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
    mask = args.mask
    class_ids = args.class_ids
    prob_thresholds = args.prob_thresholds
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    if len(class_ids) != len(prob_thresholds):
        raise ValueError("class_ids (%s) and prob_thresholds (%s) must have same length!"
                         % (class_ids, prob_thresholds))

    do(infile, mask, outfile, class_ids, prob_thresholds, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("prob_to_class_with_mask starting...")
        begin_time = datetime.now()
        main()

        logger.info("prob_to_class_with_mask all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
