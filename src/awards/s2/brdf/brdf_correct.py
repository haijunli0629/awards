#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#

import logging

import numba as nb
import numpy as np
from osgeo import gdal

from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.s2.brdf import c_factor
from awards.s2.brdf.c_factor import ANGLE_SCALE, SR_SCALE, BrdfParam
from awards.util import file_util

logger = logging.getLogger(__name__)


@DeprecationWarning
def core_calculation_fixed_lat(param: BrdfParam,
                               arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                               lat):
    arr_norm_vza = np.zeros(shape=arr_in.shape)  # normalized to nadir view, vza = 0
    # view-solar relative azimuth angle
    arr_raa = arr_vaa - arr_saa
    # Definition of the azimuthalangles is unimportant because at nadir the BRDF
    # is independent of theazimuthal geometry (Roy, D. P. et al., 2016)
    # arr_nadir_raa = np.full(arr_in.shape, 180)
    arr_norm_raa = np.full(arr_in.shape, 0)

    # fixed center lat for each tile
    # Zhang, H.K., Roy, D.P., & Kovalskyy, V. (2016). Optimal Solar Geometry Definition for Global LongTerm Landsat T
    # ime-Series Bidirectional Reflectance Normalization. IEEE Transactions on Geoscience and Remote Sensing, 54, 1410-1418.
    # 6th degree polynominal function as HLS v1.4
    k6 = 6.15 * 10 ** -11
    k5 = -1.95 * 10 ** -9
    k4 = -9.48 * 10 ** -7
    k3 = 2.4 * 10 ** -5
    k2 = 0.0119
    k1 = -0.127
    k0 = 31
    fixed_sza = k6 * (lat ** 6) + k5 * (lat ** 5) + k4 * (lat ** 4) + \
                k3 * (lat ** 3) + k2 * (lat ** 2) + k1 * lat + k0
    arr_norm_sza = np.full(arr_in.shape, fixed_sza)

    logger.debug("calculate c-factor equations...")
    # normalize to the SZA as a function of central latitude
    arr_c_numerators = c_factor.cal_modis_sr_term(sza=arr_norm_sza, vza=arr_norm_vza, raa=arr_norm_raa,
                                                  f_iso=param.f_iso, f_vol=param.f_vol, f_geo=param.f_geo)
    arr_c_denominators = c_factor.cal_modis_sr_term(sza=arr_sza, vza=arr_vza, raa=arr_raa,
                                                    f_iso=param.f_iso, f_vol=param.f_vol, f_geo=param.f_geo)
    arr_c_factors = arr_c_numerators / arr_c_denominators
    # NBAR with scale of 10000, and mask of nodata
    arr_nbar = arr_c_factors * arr_in * SR_SCALE * arr_mask
    return arr_nbar


# @nb.jit(nopython=True, parallel=True)
@nb.jit(nopython=True, parallel=False)
def _core_calculation_numba(arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                            f_iso, f_vol, f_geo, nodata=const.Int16_NoData):
    arr_norm_vza = np.zeros(shape=arr_in.shape)  # normalized to nadir view, vza = 0
    # view-solar relative azimuth angle
    arr_raa = arr_vaa - arr_saa
    # Definition of the azimuthalangles is unimportant because at nadir the BRDF
    # is independent of theazimuthal geometry (Roy, D. P. et al., 2016)
    # arr_nadir_raa = np.full(arr_in.shape, 180)
    arr_norm_raa = np.full(arr_in.shape, 0)

    # logger.debug("calculate c-factor equations...")
    # normalize to the initial SZA for each pixel
    arr_c_numerators = c_factor.cal_modis_sr_term(sza=arr_sza, vza=arr_norm_vza, raa=arr_norm_raa,
                                                  f_iso=f_iso, f_vol=f_vol, f_geo=f_geo)
    arr_c_denominators = c_factor.cal_modis_sr_term(sza=arr_sza, vza=arr_vza, raa=arr_raa,
                                                    f_iso=f_iso, f_vol=f_vol, f_geo=f_geo)
    arr_c_factors = arr_c_numerators / arr_c_denominators
    # NBAR with scale of 10000; clip to safe int16 range before casting and write nodata on masked pixels
    raw_nbar = arr_c_factors * arr_in * SR_SCALE
    out = np.empty(arr_in.shape, dtype=np.int16)
    for i in range(arr_in.size):
        if arr_mask.flat[i] == 0 or not np.isfinite(raw_nbar.flat[i]):
            out.flat[i] = nodata
        else:
            v = round(raw_nbar.flat[i])
            if v > 32767:
                v = 32767
            elif v < -32767:
                v = -32767
            out.flat[i] = np.int16(v)
    return out


def core_calculation(param: BrdfParam,
                     arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                     nodata=const.Int16_NoData):
    return _core_calculation_numba(arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                                   param.f_iso, param.f_vol, param.f_geo, nodata)


def do(infile, band, sza_file, saa_file, vza_file, vaa_file, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    img_info = ImgBasicInfo(infile)
    in_nodata = img_info.nodata
    if in_nodata is None:
        in_nodata = const.Int16_NoData
    out_nodata = const.Int16_NoData
    logger.debug("do brdf correction for infile: %s" % infile)

    arr_in_int = gdal_func.readFile2Arr1d(infile)
    arr_mask = (arr_in_int != in_nodata).astype(np.uint8)  # 1 = valid, 0 = nodata

    arr_in = arr_in_int / SR_SCALE
    arr_sza = gdal_func.readFile2Arr1d(sza_file) / ANGLE_SCALE
    arr_saa = gdal_func.readFile2Arr1d(saa_file) / ANGLE_SCALE
    arr_vza = gdal_func.readFile2Arr1d(vza_file) / ANGLE_SCALE
    arr_vaa = gdal_func.readFile2Arr1d(vaa_file) / ANGLE_SCALE

    brdf_param = c_factor.BRDF_PARAMS[band]
    arr_nbar = core_calculation(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask, nodata=out_nodata)

    # lat, lon = gdal_func.get_center_latlon(infile)
    # arr_nbar = core_calculation_fixed_lat(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask, lat)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(infile, outfile, arr_nbar, gdal_dtype=gdal.GDT_Int16,
                                      noData=out_nodata, with_overwrite=with_overwrite)

