#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# build cloud mask from SCL image
import logging

import numpy as np
from osgeo import gdal

from awards.common import const, func, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.common.img import S2BandImgSpace
from awards.util import file_util
from awards.vi import (
    cal_evi,
    cal_ireci,
    cal_nbr,
    cal_ndbi,
    cal_ndsi,
    cal_ndti,
    cal_ndvi,
    cal_ndwi,
    cal_nirv,
    cal_rep,
    cal_savi,
    cal_swsw,
)

logger = logging.getLogger(__name__)

BASIC_CMD = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=Float32 ' \
                              '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '

BASIC_CMD_WITHOUT_TYPE = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff ' \
                                           '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '

# normalized ratio of SWIR1 and SWIR2: (SWIR1-SWRI2)/(SWIR1+SWIR2)
EXPR_SWSW = "numpy.divide(A.astype(numpy.float64) - B.astype(numpy.float64), A.astype(numpy.float64) + B.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(A.astype(numpy.float64) + B.astype(numpy.float64))!=0)"

# P, V. D. A., et al. (1997). "Using thematic mapper data to identify contrasting soil plains and tillage practices."
# Photogrammetric Engineering and Remote Sensing 63: 87-93.
# (SWIR1 - SWIR2)/(SWIR1 + SWIR2)
EXPR_NDTI = "numpy.divide(A.astype(numpy.float64) - B.astype(numpy.float64), A.astype(numpy.float64) + B.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(A.astype(numpy.float64) + B.astype(numpy.float64))!=0)"

# Tucker C.J. Red and photographic infrared linear combinations for monitoring vegetation
# Remote Sens. Environ., 8 (2) (1979), pp. 127-150
# (NIR - R)/(NIR + R)
EXPR_NDVI = "numpy.divide(B.astype(numpy.float64) - A.astype(numpy.float64), B.astype(numpy.float64) + A.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(B.astype(numpy.float64) + A.astype(numpy.float64))!=0)"

# Gao B C. NDWI—A normalized difference water index for remote sensing of vegetation liquid water from space[J].
# Remote sensing of environment, 1996, 58(3): 257-266.
# (NIR - SWIR1)/( NIR + SWIR1)
EXPR_NDWI = "numpy.divide(A.astype(numpy.float64) - B.astype(numpy.float64), A.astype(numpy.float64) + B.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(A.astype(numpy.float64) + B.astype(numpy.float64))!=0)"

# Salomonson V V, Appel I. Estimating fractional snow cover from MODIS using the normalized difference snow index[J].
# Remote sensing of environment, 2004, 89(3): 351-360.
# (GREEN - SWIR1)/(GREEN + SWIR1)
EXPR_NDSI = "numpy.divide(A.astype(numpy.float64) - B.astype(numpy.float64), A.astype(numpy.float64) + B.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(A.astype(numpy.float64) + B.astype(numpy.float64))!=0)"

# Zha Y, Gao J, Ni S. Use of normalized difference built-up index in automatically mapping urban areas from TM
# imagery[J]. International journal of remote sensing, 2003, 24(3): 583-594.
# (SWIR1 - NIR)/(SWIR1 + NIR)
EXPR_NDBI = "numpy.divide(B.astype(numpy.float64) - A.astype(numpy.float64), B.astype(numpy.float64) + A.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(B.astype(numpy.float64) + A.astype(numpy.float64))!=0)"

# Key, C. H. and N. C. Benson (2006). Landscape Assessment: Ground measure of severity, the Composite Burn Index;
# and Remote sensing of severity, the Normalized Burn Ratio. Ogden, UT.
# (NIR - SWIR2)/( NIR + SWIR2)
# for model features, we do not use NBR, since we already have NDWI
EXPR_NBR = "numpy.divide(A.astype(numpy.float64) - B.astype(numpy.float64), A.astype(numpy.float64) + B.astype(numpy.float64), out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), where=(A.astype(numpy.float64) + B.astype(numpy.float64))!=0)"

# Huete, A., Didan, K., Miura, T., Rodriguez, E.P., Gao, X. and Ferreira, L.G., 2002. Overview of the radiometric and
# biophysical performance of the MODIS vegetation indices. Remote sensing of environment, 83(1-2), pp.195-213.
# 2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)
# blue -> A, red -> B, nir -> C  # fix calculation EVI 2023/01/15
# ======= this is NOT a simple ratio relationship, so we should use real SR in [0.0, 1.0] ======
EXPR_EVI = (
    "numpy.divide("
    "2.5 * (C.astype(numpy.float64) - B.astype(numpy.float64)), "
    "C.astype(numpy.float64) + 6.0 * B.astype(numpy.float64) - 7.5 * A.astype(numpy.float64) + 1.0, "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(C.astype(numpy.float64) + 6.0 * B.astype(numpy.float64) - 7.5 * A.astype(numpy.float64) + 1.0)!=0"
    ")"
)
FORMAT_EVI = (
    "numpy.divide("
    "2.5 * (C.astype(numpy.float64) - B.astype(numpy.float64)) * {0}, "
    "(C.astype(numpy.float64) + 6.0 * B.astype(numpy.float64) - 7.5 * A.astype(numpy.float64)) * {0} + 1.0, "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=((C.astype(numpy.float64) + 6.0 * B.astype(numpy.float64) - 7.5 * A.astype(numpy.float64)) * {0} + 1.0)!=0"
    ")"
)  # scale to real SR

# Huete A R. A soil-adjusted vegetation index (SAVI)[J]. Remote sensing of environment, 1988, 25(3): 295-309.
# (NIR - RED) / (NIR + RED + L) * (1 + L)
# L = 0.5
# ======= this is NOT a simple ratio relationship, so we should use real SR in [0.0, 1.0] ======
EXPR_SAVI = (
    "numpy.divide("
    "(B.astype(numpy.float64) - A.astype(numpy.float64)) * 1.5, "
    "B.astype(numpy.float64) + A.astype(numpy.float64) + 0.5, "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(B.astype(numpy.float64) + A.astype(numpy.float64) + 0.5)!=0"
    ")"
)
FORMAT_SAVI = (
    "numpy.divide("
    "(B.astype(numpy.float64) - A.astype(numpy.float64)) * {0} * 1.5, "
    "(B.astype(numpy.float64) + A.astype(numpy.float64)) * {0} + 0.5, "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=((B.astype(numpy.float64) + A.astype(numpy.float64)) * {0} + 0.5)!=0"
    ")"
)  # scale to real SR

# Frampton W J, Dash J, Watmough G, et al. Evaluating the capabilities of Sentinel-2 for quantitative estimation of
# biophysical variables in vegetation[J]. ISPRS journal of photogrammetry and remote sensing, 2013, 82: 83-92.
# 705 + 35 * ((((RE3 + R)/2) - RE1)/(RE2 - RE1))
# 705 + 35 * ((((B7 + B4)/2) - B5)/(B6 - B5))
# B4: A, B5: B, B6: C, B7: D
# Red Edge Position
EXPR_REP = (
    "numpy.where("
    "(C.astype(numpy.float64) != B.astype(numpy.float64)), "
    "705.0 + 35.0 * numpy.divide("
    "((D.astype(numpy.float64) + A.astype(numpy.float64)) / 2.0) - B.astype(numpy.float64), "
    "C.astype(numpy.float64) - B.astype(numpy.float64), "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(C.astype(numpy.float64) != B.astype(numpy.float64))"
    "), "
    "numpy.nan)"
)

# Frampton W J, Dash J, Watmough G, et al. Evaluating the capabilities of Sentinel-2 for quantitative estimation of
# biophysical variables in vegetation[J]. ISPRS journal of photogrammetry and remote sensing, 2013, 82: 83-92.
# Inverted Red-Edge Chlorophyll Index
# (RE3 - R)/(RE1/RE2) = (RE3 - R) * RE2 / RE1
# B4: A, B5: B, B6: C, B7: D
# ======= this is NOT a simple ratio relationship, so we should use real SR in [0.0, 1.0] ======
EXPR_IRECI = (
    "numpy.divide("
    "(D.astype(numpy.float64) - A.astype(numpy.float64)) * C.astype(numpy.float64), "
    "B.astype(numpy.float64), "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(B.astype(numpy.float64) != 0) & (C.astype(numpy.float64) != 0)"
    ")"
)
FORMAT_IRECI = (
    "numpy.divide("
    "(D.astype(numpy.float64) - A.astype(numpy.float64)) * {0} * C.astype(numpy.float64), "
    "B.astype(numpy.float64), "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(B.astype(numpy.float64) != 0) & (C.astype(numpy.float64) != 0)"
    ")"
)

# Badgley, G., Field, C.B. and Berry, J.A., 2017. Canopy near-infrared reflectance and terrestrial photosynthesis.
# Science advances, 3(3), p.e1602244.
# NIRv = NDVI * NIR = (NIR - R) / (NIR + R) * NIR
#                   = (B - A) / (B + A) * B
EXPR_NIRv = (
    "numpy.divide("
    "B.astype(numpy.float64) - A.astype(numpy.float64), "
    "B.astype(numpy.float64) + A.astype(numpy.float64), "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(B.astype(numpy.float64) + A.astype(numpy.float64))!=0"
    ") * B.astype(numpy.float64)"
)
FORMAT_NIRv = (
    "numpy.divide("
    "B.astype(numpy.float64) - A.astype(numpy.float64), "
    "B.astype(numpy.float64) + A.astype(numpy.float64), "
    "out=numpy.full_like(A, numpy.nan, dtype=numpy.float64), "
    "where=(B.astype(numpy.float64) + A.astype(numpy.float64))!=0"
    ") * B.astype(numpy.float64) * {0}"
)  # scale to real SR


@DeprecationWarning
def limit_range(infile, outfile, min_val=-1.0, max_val=1.0):
    """ limit valid range [-1, 1] """
    logger.debug("limit_range, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)
    expression = 'A * logical_and(A >= %s, A <= %s)' % (min_val, max_val)
    cmd_args = '-A %s --allBands=A --outfile=%s --calc="%s"' % (infile, outfile, expression)
    cmd = [BASIC_CMD + cmd_args]
    func.run_cmd(cmd, shell=True)


def scale(infile, outfile, scale_factor=10000, gdtype=const.Int16, nodata=const.Int16_NoData):
    """ limit valid range [-1, 1] """
    logger.debug("scale with %s, infile: %s, outfile: %s" % (scale_factor, infile, outfile))
    func.mkdir_for_file(outfile)
    other_args = ' --type=%s --NoDataValue=%s' % (gdtype, nodata)
    expression = 'A * %s' % scale_factor
    cmd_args = ' -A %s --allBands=A --outfile=%s --calc="%s"' % (infile, outfile, expression)
    cmd = [BASIC_CMD_WITHOUT_TYPE + other_args + cmd_args]
    func.run_cmd(cmd, shell=True)


def scale_and_limit(infile, outfile, scale_factor=10000, ini_min_val=-1, ini_max_val=1, dtype=const.Int16,
                    nodata=const.Int16_NoData):
    """ limit valid range [ini_min_val, ini_max_val] and map invalid/out-of-range pixels to nodata """
    logger.debug("scale_and_limit, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)
    other_args = ' --type=%s --NoDataValue=%s' % (dtype, nodata)
    expression = 'numpy.where(numpy.isfinite(A) & (A >= {1}) & (A <= {2}), numpy.rint(A * {0}), {3})'.format(
        scale_factor, ini_min_val, ini_max_val, nodata)
    cmd_args = ' -A %s --allBands=A --outfile=%s --calc="%s"' % (infile, outfile, expression)
    cmd = [BASIC_CMD_WITHOUT_TYPE + other_args + cmd_args]
    func.run_cmd(cmd, shell=True)


def gen_tmp_vrt(outfile, suffix='vrt'):
    outdir = func.get_dir_in_path(outfile)
    filename = func.get_filename_in_path(outfile)
    tmp_outfile = "%s/tmp.%s.%s" % (outdir, filename, suffix)
    return tmp_outfile


def cal_vi(img_space: S2BandImgSpace, vi_list, outdir, outfile_prefix, outfile_suffix=".tif", with_overwrite=False,
           with_nnir_calc=False):
    if len(vi_list) == 0:
        raise ValueError("vi_list is empty!")

    success = True
    blue = img_space.blue
    green = img_space.green
    red = img_space.red
    re1 = img_space.re1
    re2 = img_space.re2
    re3 = img_space.re3
    if with_nnir_calc:
        # for HLS, we use nnir to calculate VIs, it's the common band in L8 and MSI (the NIR Broad only exist in MSI)
        nir = img_space.nnir
    else:
        nir = img_space.nir
    swir1 = img_space.swir1
    swir2 = img_space.swir2
    # swsw
    if const.VI_SWSW in vi_list:
        logger.info("cal VI_SWSW...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_SWSW, outfile_suffix)
        success &= cal_swsw.do(swir1, 1, swir2, 1, outfile, with_overwrite)
    # ndvi
    if const.VI_NDVI in vi_list:
        logger.info("cal VI_NDVI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NDVI, outfile_suffix)
        success &= cal_ndvi.do(red, 1, nir, 1, outfile, with_overwrite)
    # evi
    if const.VI_EVI in vi_list:
        logger.info("cal VI_EVI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_EVI, outfile_suffix)
        success &= cal_evi.do(blue, 1, red, 1, nir, 1, outfile, with_overwrite)
    # ireci
    if const.VI_IRECI in vi_list:
        logger.info("cal VI_IRECI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_IRECI, outfile_suffix)
        success &= cal_ireci.do(red, 1, re1, 1, re2, 1, re3, 1, outfile, with_overwrite)
    # ndbi
    if const.VI_NDBI in vi_list:
        logger.info("cal VI_NDBI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NDBI, outfile_suffix)
        success &= cal_ndbi.do(nir, 1, swir1, 1, outfile, with_overwrite)
    # ndsi
    if const.VI_NDSI in vi_list:
        logger.info("cal VI_NDSI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NDSI, outfile_suffix)
        success &= cal_ndsi.do(green, 1, swir1, 1, outfile, with_overwrite)
    # ndwi
    if const.VI_NDWI in vi_list:
        logger.info("cal VI_NDWI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NDWI, outfile_suffix)
        success &= cal_ndwi.do(nir, 1, swir1, 1, outfile, with_overwrite)
    # rep
    if const.VI_REP in vi_list:
        logger.info("cal VI_REP...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_REP, outfile_suffix)
        success &= cal_rep.do(red, 1, re1, 1, re2, 1, re3, 1, outfile, with_overwrite)
    # savi
    if const.VI_SAVI in vi_list:
        logger.info("cal VI_SAVI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_SAVI, outfile_suffix)
        success &= cal_savi.do(red, 1, nir, 1, outfile, with_overwrite)
    # nbr
    if const.VI_NBR in vi_list:
        logger.info("cal VI_NBR...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NBR, outfile_suffix)
        success &= cal_nbr.do(nir, 1, swir2, 1, outfile, with_overwrite)
    # ndti
    if const.VI_NDTI in vi_list:
        logger.info("cal VI_NDTI...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NDTI, outfile_suffix)
        success &= cal_ndti.do(swir1, 1, swir2, 1, outfile, with_overwrite)
    # nirv
    if const.VI_NIRv in vi_list:
        logger.info("cal VI_NIRv...")
        outfile = "%s/%s%s%s" % (outdir, outfile_prefix, const.VI_NIRv, outfile_suffix)
        success &= cal_nirv.do(red, 1, nir, 1, outfile, with_overwrite)

    return success


SCALE_FACTOR = 10000


def _finalize_vi_arr(val, valid_mask, min_val=-1.0, max_val=1.0, scale_factor=SCALE_FACTOR,
                     nodata=const.Int16_NoData):
    in_range = valid_mask & np.isfinite(val) & (val >= min_val) & (val <= max_val)
    out = np.full(val.shape, nodata, dtype=np.int16)
    out[in_range] = np.rint(val[in_range] * scale_factor).astype(np.int16)
    return out


def cal_swsw_by_arr(info: ImgBasicInfo, swir1, swir2, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
        return
    valid = (swir1 != info.nodata) & (swir2 != info.nodata)
    A = swir1.astype(np.float64)
    B = swir2.astype(np.float64)
    numerator = A - B
    denominator = A + B
    val = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid & (denominator != 0))
    arr = _finalize_vi_arr(val, valid)
    gdal_func.writeArr2TifWithInfo(info, outfile, arr, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData,
                                   with_overwrite=with_overwrite)


def cal_ndvi_by_arr(info: ImgBasicInfo, red, nir, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
        return
    valid = (red != info.nodata) & (nir != info.nodata)
    A = red.astype(np.float64)
    B = nir.astype(np.float64)
    numerator = B - A
    denominator = B + A
    val = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid & (denominator != 0))
    arr = _finalize_vi_arr(val, valid)
    gdal_func.writeArr2TifWithInfo(info, outfile, arr, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData,
                                   with_overwrite=with_overwrite)


def cal_evi_by_arr(info: ImgBasicInfo, blue, red, nir, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
        return
    valid = (blue != info.nodata) & (red != info.nodata) & (nir != info.nodata)
    A = blue.astype(np.float64) * 0.0001
    B = red.astype(np.float64) * 0.0001
    C = nir.astype(np.float64) * 0.0001
    numerator = 2.5 * (C - B)
    denominator = C + 6.0 * B - 7.5 * A + 1.0
    val = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid & (denominator != 0))
    arr = _finalize_vi_arr(val, valid)
    gdal_func.writeArr2TifWithInfo(info, outfile, arr, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData,
                                   with_overwrite=with_overwrite)


def cal_ndwi_by_arr(info: ImgBasicInfo, nir, swir1, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
        return
    valid = (nir != info.nodata) & (swir1 != info.nodata)
    A = nir.astype(np.float64)
    B = swir1.astype(np.float64)
    numerator = A - B
    denominator = A + B
    val = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid & (denominator != 0))
    arr = _finalize_vi_arr(val, valid)
    gdal_func.writeArr2TifWithInfo(info, outfile, arr, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData,
                                   with_overwrite=with_overwrite)


def cal_nirv_by_arr(info: ImgBasicInfo, red, nir, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}, skip")
        return
    valid = (red != info.nodata) & (nir != info.nodata)
    A = red.astype(np.float64)
    B = nir.astype(np.float64)
    numerator = B - A
    denominator = B + A
    ndvi = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid & (denominator != 0))
    val = ndvi * (B * 0.0001)
    arr = _finalize_vi_arr(val, valid)
    gdal_func.writeArr2TifWithInfo(info, outfile, arr, gdal_dtype=gdal.GDT_Int16, noData=const.Int16_NoData,
                                   with_overwrite=with_overwrite)
