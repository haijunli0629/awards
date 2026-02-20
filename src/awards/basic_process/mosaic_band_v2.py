#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import itertools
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
              resampleAlg='nearest', xRes=0, yRes=0):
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
        gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')
        gdal.BuildVRT(destName=tmp_vrt, srcDSOrSrcDSTab=infiles)

        info = ImgBasicInfo(infiles[0])
        gdal_dtype = info.gdal_dtype
        dtype_obj = gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype)
        dtype = np.dtype(dtype_obj).name
        nodata = info.nodata

        # average for overlap pixels
        if with_average_fn:
            logger.info("add_pixel_fn of average to vrt...")
            # this function should only be used for SR image with int16
            vrt_util.add_pixel_fn(tmp_vrt, "average", nodata=nodata,
                                  dtype=dtype, gdal_dtype=gdal_dtype, with_clip=False)

        gdal_dtype_name = gdal.GetDataTypeName(gdal_dtype)
        logger.info("gdal_dtype: %s (%s), dtype: %s, translate vrt (%s) into tif: %s" %
                    (gdal_dtype, gdal_dtype_name, dtype, tmp_vrt, outfile))
        co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES", "NUM_THREADS=ALL_CPUS"]
        options = gdal.TranslateOptions(format="GTiff", creationOptions=co, outputType=gdal_dtype,
                                        resampleAlg=resampleAlg,
                                        xRes=xRes, yRes=yRes)
        gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')  # supported in GDAL-3.3.0
        gdal.SetConfigOption('GDAL_CACHEMAX ', '1024')  # supported in GDAL-3.3.0
        gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
        os.chmod(outfile, 0o644)
        if is_overview:
            logger.info("generate overviews for tif: %s" % outfile)
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', None)  # restore default config
            gdal_func.build_overview(outfile)

    return True


def main():
    parser = argparse.ArgumentParser(description="mosaic for a single band")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-subdir",
                        "--subdir",
                        required=False,
                        help="subdir, e.g., CF_1_Week")
    parser.add_argument("-s",
                        "--suffix",
                        required=True,
                        help="input file suffix")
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
                        required=False,
                        help="no data value")
    args_util.add_arg_for_tiles(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    subdir = args.subdir
    suffix = args.suffix
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    is_overviews = args.is_overviews
    is_average = args.is_average
    xRes = args.xRes
    yRes = args.yRes

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf

    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile (%s) exists, skip." % outfile)
        return

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    if subdir is None:
        subdir = ""

    infiles = []
    for tile in tiles_list:
        cur_dir = f"{indir}/{tile}/{subdir}"
        cur_files = file_util.list_files(cur_dir, suffix, recursive=False)
        infiles.append(cur_files)

    all_files = list(itertools.chain.from_iterable(infiles))
    logger.info("infiles count: %s" % len(all_files))
    # for infile in all_files:
    #     logger.info(f"file:[{infile}]")

    do_mosaic(all_files, outfile, is_average, is_overviews, with_overwrite, xRes=xRes, yRes=yRes)


if __name__ == '__main__':
    try:
        logger.info("mosaic_band_v2 starting...")
        begin_time = datetime.now()
        main()

        logger.info("mosaic_band_v2 all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
