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


def do(ref_file, pred_file, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    arr_ref = gdal_func.readFile2Arr1d(ref_file)
    arr_pred = gdal_func.readFile2Arr1d(pred_file)

    arr_ref[arr_ref == 255] = 0
    arr_pred[arr_pred == 255] = 0
    arr_ref[arr_ref == -32768] = 0
    arr_pred[arr_pred == -32768] = 0
    arr_ref[arr_ref == 32768] = 0
    arr_pred[arr_pred == 32768] = 0
    df = pd.DataFrame()
    df[COL_REF] = arr_ref.astype(str)
    df[COL_PRED] = arr_pred.astype(str)
    df[COL_DIFF] = (df[COL_REF] + df[COL_PRED]).astype(int)

    arr1d = df[COL_DIFF].values

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(reference_file=ref_file, outfile=outfile, arr1d=arr1d, noData=255)


def main():
    parser = argparse.ArgumentParser(description="difference between reference and prediction")
    parser.add_argument("-ref",
                        "--ref_file",
                        required=True,
                        help="reference file")
    parser.add_argument("-pred",
                        "--pred_file",
                        required=True,
                        help="prediction file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    ref_file = args.ref_file
    pred_file = args.pred_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(ref_file, pred_file, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("diff_ref_pred starting...")
        begin_time = datetime.now()
        main()

        logger.info("diff_ref_pred all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
