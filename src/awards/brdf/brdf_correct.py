#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#

import argparse
import logging
import sys
from datetime import datetime

import numba as nb
import numpy as np

from awards.brdf import c_factor
from awards.brdf.c_factor import ANGLE_SCALE, SR_SCALE, BrdfParam
from awards.common import const, gdal_func
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util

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
                            f_iso, f_vol, f_geo):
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
    # NBAR with scale of 10000, and mask of nodata
    arr_nbar = (arr_c_factors * arr_in * SR_SCALE * arr_mask).astype(np.int16)
    return arr_nbar


def core_calculation(param: BrdfParam,
                     arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask):
    return _core_calculation_numba(arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask,
                                   param.f_iso, param.f_vol, param.f_geo)


def do(infile, band, sza_file, saa_file, vza_file, vaa_file, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    img_info = ImgBasicInfo(infile)
    nodata = img_info.nodata
    if nodata is None:
        nodata = const.Int16_NoData
    logger.debug("do brdf correction for infile: %s" % infile)

    arr_in_int = gdal_func.readFile2Arr1d(infile)
    arr_mask = np.ma.masked_not_equal(arr_in_int, nodata).mask  # no data mask

    arr_in = arr_in_int / SR_SCALE
    arr_sza = gdal_func.readFile2Arr1d(sza_file) / ANGLE_SCALE
    arr_saa = gdal_func.readFile2Arr1d(saa_file) / ANGLE_SCALE
    arr_vza = gdal_func.readFile2Arr1d(vza_file) / ANGLE_SCALE
    arr_vaa = gdal_func.readFile2Arr1d(vaa_file) / ANGLE_SCALE

    brdf_param = c_factor.BRDF_PARAMS[band]
    arr_nbar = core_calculation(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask)

    # lat, lon = gdal_func.get_center_latlon(infile)
    # arr_nbar = core_calculation_fixed_lat(brdf_param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask, lat)

    logger.info("write outfile: %s" % outfile)
    gdal_func.writeArr2TifWithRefFile(infile, outfile, arr_nbar, noData=nodata)


def main():
    parser = argparse.ArgumentParser(description="correct BRDF effects by c-factor")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input band file to correct")
    parser.add_argument("-b",
                        "--band",
                        required=True,
                        help="band name, eg: B02")
    parser.add_argument("-sza",
                        "--sza_file",
                        required=True,
                        help="solar zenith angle band")
    parser.add_argument("-saa",
                        "--saa_file",
                        required=True,
                        help="solar azimuth angle band")
    parser.add_argument("-vza",
                        "--vza_file",
                        required=True,
                        help="view zenith angle band")
    parser.add_argument("-vaa",
                        "--vaa_file",
                        required=True,
                        help="view azimuth angle band")
    parser.add_argument("-o",
                        "--outfile",
                        help="output file")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    band = args.band
    sza_file = args.sza_file
    saa_file = args.saa_file
    vza_file = args.vza_file
    vaa_file = args.vaa_file
    outfile = args.outfile
    with_overwrite = args.with_overwrite
    do(infile, band, sza_file, saa_file,
       vza_file, vaa_file, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("brdf_correct starting...")
        begin_time = datetime.now()
        main()
        logger.info("brdf_correct all done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
