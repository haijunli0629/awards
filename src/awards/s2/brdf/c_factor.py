#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/10/14, 16:15:39
#
#

import logging

import numba as nb
import numpy as np
import pandas as pd
import scipy.ndimage
from numpy import arccos, arctan, cos, pi, radians, sin, sqrt, tan
from scipy import interpolate

from awards.common import const
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)
# scale factor to save as int16
ANGLE_SCALE = 100
SR_SCALE = 10000


class BrdfParam:
    def __init__(self, f_iso, f_vol, f_geo):
        self.f_iso = f_iso
        self.f_vol = f_vol
        self.f_geo = f_geo
        return

    def __repr__(self):
        return "BRDFParam(f_iso=%s, f_vol=%s, f_geo=%s)" % (self.f_iso, self.f_vol, self.f_geo)

    def __str__(self):
        return "BRDFParam(f_iso=%s, f_vol=%s, f_geo=%s)" % (self.f_iso, self.f_vol, self.f_geo)

    def to_string(self):
        return "BRDFParam(f_iso=%s, f_vol=%s, f_geo=%s)" % (self.f_iso, self.f_vol, self.f_geo)


# Global BRDF parameters
# visible and NIR/SWIR bands: Roy, D.P., Li, J., Zhang, H.K., Yan, L., Huang, H. and Li, Z., 2017. Examination of
# Sentinel-2A multi-spectral instrument (MSI) reflectance anisotropy and the suitability of a general method to
# normalize MSI reflectance to nadir BRDF adjusted reflectance. Remote Sensing of Environment, 199, pp.25-38.
#
# for red-edge bands: Roy, D.P., Li, Z. and Zhang, H.K., 2017. Adjustment of Sentinel-2 multi-spectral
# instrument (MSI) Red-Edge band reflectance to Nadir BRDF adjusted reflectance (NBAR) and quantification
# of red-edge band BRDF effects. Remote Sensing, 9(12), p.1325.

# BRDF_PARAMS = {
#     const.SR_BLUE:  BrdfParam(0.0774, 0.0079, 0.0372),
#     const.SR_GREEN: BrdfParam(0.1306, 0.0178, 0.058),
#     const.SR_RED: BrdfParam(0.169, 0.0227, 0.0574),
#     const.SR_RED_EDGE_1: BrdfParam(0.2085, 0.0256, 0.0845),
#     const.SR_RED_EDGE_2: BrdfParam(0.2316, 0.0273, 0.1003),
#     const.SR_RED_EDGE_3: BrdfParam(0.2599, 0.0294, 0.1197),
#     const.SR_NIR: BrdfParam(0.3093, 0.033, 0.1535),
#     const.SR_NNIR: BrdfParam(0.3093, 0.033, 0.1535),
#     const.SR_SWIR1: BrdfParam(0.343, 0.0453, 0.1154),
#     const.SR_SWIR2: BrdfParam(0.2658, 0.0387, 0.0639),
# }

BRDF_PARAMS = {
    const.S2_BLUE:  BrdfParam(f_iso=0.0774, f_vol=0.0372, f_geo=0.0079),
    const.S2_GREEN: BrdfParam(f_iso=0.1306, f_vol=0.058, f_geo=0.0178),
    const.S2_RED: BrdfParam(f_iso=0.169, f_vol=0.0574, f_geo=0.0227),
    const.S2_RED_EDGE_1: BrdfParam(f_iso=0.2085, f_vol=0.0845, f_geo=0.0256),
    const.S2_RED_EDGE_2: BrdfParam(f_iso=0.2316, f_vol=0.1003, f_geo=0.0273),
    const.S2_RED_EDGE_3: BrdfParam(f_iso=0.2599, f_vol=0.1197, f_geo=0.0294),
    const.S2_NIR: BrdfParam(f_iso=0.3093, f_vol=0.1535, f_geo=0.033),
    const.S2_NNIR: BrdfParam(f_iso=0.3093, f_vol=0.1535, f_geo=0.033),
    const.S2_SWIR1: BrdfParam(f_iso=0.343, f_vol=0.1154, f_geo=0.0453),
    const.S2_SWIR2: BrdfParam(f_iso=0.2658, f_vol=0.0639, f_geo=0.0387),
}


# @nb.jit(nopython=True, parallel=True)
@nb.jit(nopython=True, parallel=False)
def sec(x):
    # sec(x)=1/cos(x)
    return 1 / cos(x)


# @nb.jit(nopython=True, parallel=True)
@nb.jit(nopython=True, parallel=False)
def cal_kernel_vol(sza_degree, vza_degree, raa_degree):
    """ calculate K_vol from angles in degree:
        sza: solar zenith angle
        vza: view zenith angle
        raa: view-solar relative azimuth angle
        @see Lucht, W., Schaaf, C.B. and Strahler, A.H., 2000. An algorithm for the retrieval of albedo from space
        using semiempirical BRDF models. IEEE Transactions on Geoscience and Remote sensing, 38(2), pp.977-998.

        also @see the matlab version:
        https://github.com/GERSL/Preprocessing-Tools/blob/master/BRDFAdjust.m
    """
    sza = radians(sza_degree)
    vza = radians(vza_degree)
    raa = radians(raa_degree)
    # phase angle
    cos_pa = cos(sza) * cos(vza) + sin(sza) * sin(vza) * cos(raa)
    shape = cos_pa.shape
    arr_neg_1 = np.full(shape, -1)
    arr_1 = np.full(shape, 1)
    pa = arccos(np.maximum(arr_neg_1, np.minimum(cos_pa, arr_1)))
    # eq.38
    kernel = ((pi / 2 - pa) * cos(pa) + sin(pa)) / (cos(sza) + cos(vza)) - (pi / 4)
    return kernel


# @nb.jit(nopython=True, parallel=True)
@nb.jit(nopython=True, parallel=False)
def cal_kernel_geo(sza_degree, vza_degree, raa_degree):
    """ calculate K_geo from angles in degree:
        sza: solar zenith angle
        vza: view zenith angle
        raa: view-solar relative azimuth angle
        @see Lucht, W., Schaaf, C.B. and Strahler, A.H., 2000. An algorithm for the retrieval of albedo from space
        using semiempirical BRDF models. IEEE Transactions on Geoscience and Remote sensing, 38(2), pp.977-998.

        also @see the matlab version:
        https://github.com/GERSL/Preprocessing-Tools/blob/master/BRDFAdjust.m
    """
    b = 1
    r = 1
    h = 2
    sza = radians(sza_degree)
    vza = radians(vza_degree)
    raa = radians(raa_degree)

    shape = sza.shape
    arr_0 = np.full(shape, 0)
    arr_neg_1 = np.full(shape, -1)
    arr_1 = np.full(shape, 1)

    # eq.44
    theta_s1 = arctan(np.maximum(arr_0, b / r * tan(sza)))
    theta_v1 = arctan(np.maximum(arr_0, b / r * tan(vza)))
    # phase angle, eq.43
    cos_pa = cos(theta_s1) * cos(theta_v1) + sin(theta_s1) * sin(theta_v1) * cos(raa)
    pa = arccos(np.maximum(arr_neg_1, np.minimum(cos_pa, arr_1)))
    # eq.42
    d_sum = tan(theta_s1) ** 2 + tan(theta_v1) ** 2 - 2 * tan(theta_s1) * tan(theta_v1) * cos(raa)
    d = sqrt(np.maximum(arr_0, d_sum))
    # eq.41
    cos_t = (h / b) * (sqrt(d ** 2 + (tan(theta_s1) * tan(theta_v1) * sin(raa)) ** 2) /
                       (sec(theta_s1) + sec(theta_v1)))
    t = arccos(np.maximum(arr_neg_1, np.minimum(arr_1, cos_t)))
    # eq.40
    o = 1 / pi * (t - sin(t) * cos(t)) * (sec(theta_s1) + sec(theta_v1))
    o = np.maximum(arr_0, o)
    # eq. 39
    kernel = o - sec(theta_s1) - sec(theta_v1) + 1 / 2 * (1 + cos(pa)) * sec(theta_s1) * sec(theta_v1)
    return kernel


# @nb.jit(nopython=True, parallel=True)
@nb.jit(nopython=True, parallel=False)
def cal_modis_sr_term(sza, vza, raa, f_iso, f_vol, f_geo):
    kernel_vol = cal_kernel_vol(sza, vza, raa)
    kernel_geo = cal_kernel_geo(sza, vza, raa)
    sr = f_iso + f_vol * kernel_vol + f_geo * kernel_geo
    return sr


@DeprecationWarning  # needs 2 pixels at least and can not handle border pixels
def simple_bilinear_interp2d_as_int(arr_2d, tgt_width, tgt_height):
    width, height = arr_2d.shape
    fac_width = tgt_width / width
    fac_height = tgt_height / height
    arr_intp = scipy.ndimage.zoom(arr_2d, zoom=[fac_width, fac_height], order=1)    # order=1, bilinear
    arr_intp[np.isnan(arr_intp)] = -999  # replace nan before converting to int
    res = (arr_intp * ANGLE_SCALE).round().astype(int)
    res[res < 0] = 0  # replace -999 (nan) to 0
    return res


def nearest_interp2d_as_int(arr_2d, tgt_width, tgt_height):
    width, height = arr_2d.shape
    fac_width = tgt_width / width
    fac_height = tgt_height / height
    arr_intp = scipy.ndimage.zoom(arr_2d, zoom=[fac_width, fac_height], order=0)    # order=0, nearest
    arr_intp[np.isnan(arr_intp)] = -999  # replace nan before converting to int
    res = (arr_intp * ANGLE_SCALE).round().astype(int)
    res[res < 0] = 0  # replace -999 (nan) to 0
    return res


def interp2d_as_int(arr_2d, tgt_width, tgt_height):
    """ linear interpolate from 5km angles to target resolution (default: 10m) """
    valid_angle_num = S2MetaUtil.CNT_5KM_ANGLE - 1  # 22, we only need 22 pixels in 5km
    df = pd.DataFrame(data=arr_2d)
    # df.to_csv("/root/tmp/tmp.arr.2d.angle.3.csv", index=False)
    # get all rows having more than 2 valid values for interp1d in rows
    valid_cnt_series = df.count(axis=1)
    # first/last idx for row having more than 2 valid values
    # to ensure that there are at least 2 values for interpolation in row direction
    idx_valid_cnt_first = valid_cnt_series.replace([0, 1], np.nan).first_valid_index()
    idx_valid_cnt_last = valid_cnt_series.replace([0, 1], np.nan).last_valid_index()
    if idx_valid_cnt_first is None or idx_valid_cnt_last is None:
        logger.warning("cannot use interp2d_as_int directly, try nearest_interp2d_as_int...")
        return nearest_interp2d_as_int(arr_2d, tgt_width, tgt_height)

    cnt = len(df)
    df_intp_row = df.copy().iloc[idx_valid_cnt_first:idx_valid_cnt_last + 1]
    # interp1d for rows in vertical (column) direction
    for idx, row in df_intp_row.iterrows():
        first = int(row.first_valid_index())
        last = int(row.last_valid_index())
        x = np.arange(first, last + 1)
        y = df.iloc[idx, first:last + 1].values
        f = interpolate.interp1d(x, y, fill_value='extrapolate')
        tgt_x = np.arange(0, cnt)
        df_intp_row.loc[idx] = f(tgt_x)
    # set initial rows having less than 2 valid rows in to the df, for interp1d in cols
    for idx, row in df.iterrows():
        if idx not in df_intp_row.index:
            df_intp_row.loc[idx] = row
    df_intp_row = df_intp_row.sort_index()
    # for interp1d in cols (vertical)
    df_intp_row_col = df_intp_row.copy()
    i = 0
    for col in df_intp_row:
        column = df_intp_row[col]
        first = int(column.first_valid_index())
        last = int(column.last_valid_index())
        if first == last:  # only 1 value in current column, then we can not interpolate
            df_intp_row_col[col] = column[first]  # repeats the same value
        else:
            x = np.arange(first, last + 1)
            y = df_intp_row.iloc[first:last + 1, i].values
            f = interpolate.interp1d(x, y, fill_value='extrapolate')
            tgt_x = np.arange(0, cnt)
            df_intp_row_col[col] = f(tgt_x)
        i += 1
    # only need 22*22 grids
    df_intp_row_col_22 = df_intp_row_col.iloc[0:valid_angle_num, 0:valid_angle_num]
    xmin, xmax = 1, valid_angle_num
    ymin, ymax = 1, valid_angle_num
    x = np.linspace(xmin, xmax, num=valid_angle_num)
    y = np.linspace(ymin, ymax, num=valid_angle_num)
    z = df_intp_row_col_22.to_numpy()
    # f = interpolate.interp2d(x, y, z)  # 2d interpolation, will handle nan values
    f = interpolate.RectBivariateSpline(x, y, z)  # 2d interpolation, will NOT handle nan values, but faster

    # use linear space so your new range also goes from 0 to 22, with 10980 intervals for 10-m resolution
    x_tgt = np.linspace(xmin, xmax, tgt_width)
    y_tgt = np.linspace(ymin, ymax, tgt_height)
    res_arr_2d = f(x_tgt, y_tgt)
    # replace nan before converting to int
    rep_val = -1
    res_arr_2d[np.isnan(res_arr_2d)] = rep_val

    df_res = pd.DataFrame(data=res_arr_2d)
    df_res = df_res.multiply(ANGLE_SCALE).round().astype(int)  # rescale to int16
    arr = df_res.to_numpy()

    # replace -999 (nan) to 0
    rep_val_scale_int = rep_val * ANGLE_SCALE
    arr[arr == rep_val_scale_int] = 0
    return arr
