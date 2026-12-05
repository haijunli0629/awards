#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import logging
import multiprocessing
import os
import sys
import tempfile
from datetime import datetime

import numpy as np
from osgeo import gdal, gdal_array

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util, vrt_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

cpus = multiprocessing.cpu_count()
logger.info(f"cpus: {cpus}")


def do_mosaic(infiles, outfile, with_average_fn=True, is_overview=True, with_overwrite=False,
              resampleAlg='nearest', xRes=0, yRes=0, noData=None):
    # xRes, yRes = 0 means do not set '-tr' for gdal_translate
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile (%s) exists, skip." % outfile)
        return True
    dirname = file_util.get_dir_in_path(outfile)
    basename = file_util.get_filename_in_path(outfile)
    logger.info("dirname: %s, basename: %s" % (dirname, basename))
    file_util.mkdir(dirname)
    infiles = [x.replace('//', '/')for x in infiles]
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        logger.info("building vrt: %s" % tmp_vrt)
        info = ImgBasicInfo(infiles[0])
        if noData is None:
            noData = info.nodata
        gdal_dtype = info.gdal_dtype
        dtype_obj = gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype)
        dtype = np.dtype(dtype_obj).name

        gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')
        try:
            options = gdal.BuildVRTOptions(srcNodata=noData, VRTNodata=noData, separate=False)
            ds_vrt = gdal.BuildVRT(destName=tmp_vrt, srcDSOrSrcDSTab=infiles, options=options)
            ds_vrt = None

            # average for overlap pixels
            if with_average_fn:
                logger.info("add_pixel_fn of average to vrt...")
                vrt_util.add_pixel_fn(tmp_vrt, "average", nodata=noData,
                                      dtype=dtype, gdal_dtype=gdal_dtype, with_clip=False)

            gdal_dtype_name = gdal.GetDataTypeName(gdal_dtype)
            logger.info("gdal_dtype: %s (%s), dtype: %s, translate vrt (%s) into tif: %s" %
                        (gdal_dtype, gdal_dtype_name, dtype, tmp_vrt, outfile))
            co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES", "NUM_THREADS=ALL_CPUS"]
            options = gdal.TranslateOptions(format="GTiff", creationOptions=co, outputType=gdal_dtype,
                                            resampleAlg=resampleAlg,
                                            xRes=xRes, yRes=yRes, noData=noData)
            gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')  # supported in GDAL-3.3.0
            gdal.SetConfigOption('GDAL_CACHEMAX', '2048')  # supported in GDAL-3.3.0
            gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
            os.chmod(outfile, 0o644)
        finally:
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', None)  # always restore default config
        if is_overview:
            logger.info("generate overviews for tif: %s" % outfile)
            gdal_func.build_overview(outfile)

    return True


def main():
    parser = argparse.ArgumentParser(description="mosaic for a single band")
    parser.add_argument("-i",
                        "--infiles",
                        nargs='+',
                        required=False,
                        help="input files")
    parser.add_argument("-f",
                        "--list_file",
                        required=False,
                        help="a file containing a list of input files")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument("--without-average",
                        dest="is_average",
                        action='store_false',
                        help="whether to use average values for overlapping pixels, default is True")
    parser.add_argument("--without-overviews",
                        dest="is_overviews",
                        action='store_false',
                        help="whether to generate overviews, default is True")
    parser.add_argument("-xRes",
                        "--xRes",
                        required=False,
                        type=float,
                        default=0,
                        help="x resolution of outfile")
    parser.add_argument("-yRes",
                        "--yRes",
                        required=False,
                        type=float,
                        default=0,
                        help="y resolution of outfile")
    parser.add_argument("-nodata",
                        "--nodata",
                        type=int,
                        required=False,
                        help="no data value")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infiles = args.infiles
    list_file = args.list_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    is_overviews = args.is_overviews
    is_average = args.is_average
    xRes = args.xRes
    yRes = args.yRes
    noData = args.nodata

    if infiles is not None and len(infiles) > 0 and list_file is not None:
        raise ValueError(f"the parameter [infiles]{infiles} and [list_file] ({list_file}) should not be provided both!")

    if infiles is None and list_file is None:
        raise ValueError(f"one of the the parameters [infiles]{infiles} and [list_file] ({list_file}) should not be provided!")

    if list_file is not None:
        infiles = file_util.read_file_to_arr(list_file)

    cnt = len(infiles)
    logger.info("infiles count: %s" % cnt)
    for i, infile in enumerate(infiles):
        logger.debug(f"{i + 1}/{cnt}, file:[{infile}]")

    do_mosaic(infiles, outfile, is_average, is_overviews, with_overwrite,
              xRes=xRes, yRes=yRes, noData=noData)


if __name__ == '__main__':
    try:
        logger.info("mosaic_band starting...")
        begin_time = datetime.now()
        main()

        logger.info("mosaic_band all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
