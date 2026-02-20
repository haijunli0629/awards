#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import argparse
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.composite.core.mpi import _mpi_band
from awards.composite.core.strategy import CompositeFrequency, MedianComposite
from awards.util import ard_util, args_util, file_util, rf_util

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="count observation composite")
    parser.add_argument('-i',
                        '--base_indir',
                        help='base input dir',
                        required=True)
    parser.add_argument('-o',
                        '--base_outdir',
                        help='base output dir',
                        required=True)
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        help="which year to process, eg: 2021")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="UMT tile, eg: 21KWP")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    base_indir = args.base_indir
    base_outdir = args.base_outdir
    year = args.year
    tile = args.tile
    with_overwrite = args.with_overwrite

    nodata = const.Zero
    nodata_list = [nodata]
    band_str_list = const.LANDSAT_ARD_BAND_STR_LIST[0:6]

    # median composite of the VI band itself to get meta info
    composite = MedianComposite(CompositeFrequency.CF_1_Year, invalid_data=nodata_list)
    subpath = ard_util.build_path(tile)

    indir = f"{base_indir}/{subpath}"
    outdir = f"{base_outdir}/{subpath}"

    start_intv, end_intv = ard_util.get_start_end_intvs(f"{year}.01", f"{year}.23")

    infiles = []
    for i in range(start_intv, end_intv + 1):
        infile = f"{indir}/{i}.tif"
        if not file_util.exists(infile):
            raise ValueError(f"infile not exist: {infile}")
        infiles.append(infile)

    info = ImgBasicInfo(infiles[0])
    xsize = info.width
    ysize = info.height

    df_qa = read_qa_to_df(infiles, band_str="QF")

    for band in band_str_list:
        outfile = f"{outdir}/{tile}.{year}.med.{band}.tif"
        if file_util.exists(outfile) and not with_overwrite:
            logger.warning(f"outfile exist: {outfile}, skip...")
            continue

        logger.info(f"process {band}")

        df_input = read_bands_to_df(infiles, band)
        ini_rows = len(df_input)
        df_input = _mpi_band.validate_df_input(df_input, composite.invalid_data)  # remove rows with all Nan

        # mask df_input with QA layer
        logger.info("mask_by_qa_df...")
        df_input_qa = df_qa.iloc[df_input.index]
        df_input_msked = mask_by_qa_df(df=df_input, df_qa=df_input_qa)

        df_input_msked = _mpi_band.validate_df_input(df_input_msked, composite.invalid_data)  # remove rows with all Nan
        arr_input_idx = df_input_msked.index  # initial index

        # composite and get column idx for each pixel
        logger.info("composite numba")
        tmp_comp_val, tmp_comp_idx = composite.do_composite(df=df_input_msked, dtype=info.dtype)

        # restore composite values
        restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx, nodata=nodata, dtype=info.dtype)
        tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))

        logger.info(f"writeArr2Tif: {outfile}")
        gdal_func.writeArr2Tif(outfile, tmp_comp_val_2d, bandIndex=1, noData=nodata,
                               gdal_dtype=info.gdal_dtype, geos=info.geos, proj=info.proj)


def read_bands_to_df(infiles, band_str):
    cnt = len(infiles)
    logger.info(f"read {band_str} from {cnt} infiles...")
    df = pd.DataFrame()
    for i, infile in enumerate(infiles):
        logger.info(f"reading file {i + 1}/{cnt}: {infile}")
        band_idx = const.LANDSAT_ARD_BAND_DICT_INV.get(band_str)
        arr_1d = gdal_func.readFile2Arr1d(infile, band_idx)
        filename = file_util.get_filename_without_extension(infile)
        df[filename] = arr_1d
    return df


def read_qa_to_df(infiles, band_str="QF"):
    cnt = len(infiles)
    logger.info(f"read {band_str} from {cnt} infiles...")
    df = pd.DataFrame()
    for i, infile in enumerate(infiles):
        logger.info(f"reading file {i + 1}/{cnt}: {infile}")
        band_idx = const.LANDSAT_ARD_BAND_DICT_INV.get(band_str)
        arr_1d = gdal_func.readFile2Arr1d(infile, band_idx)
        filename = file_util.get_filename_without_extension(infile)
        df[filename] = arr_1d
    return df


# https://www.mdpi.com/2072-4292/12/3/426
# 1: Land
# 2: Water
# 15: same as code 1. Land
def mask_by_qa_df(df, df_qa, valid_values=[1, 2, 15]):
    """
    Mask values in df where corresponding df_qa entries are NOT in valid_values.

    Parameters
    ----------
    df : pd.DataFrame
        Input data to be masked.
    df_qa : pd.DataFrame
        Quality assurance DataFrame (same shape as df).
    valid_values : list, optional
        List of QA values to keep. Default is [1, 2].

    Returns
    -------
    pd.DataFrame
        Masked DataFrame with invalid values replaced by NaN.
    """
    return df.mask(~df_qa.isin(valid_values))



if __name__ == '__main__':
    """ median composite """
    try:
        begin_time = datetime.now()
        logger.info("median starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("median done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        exit(-1)

