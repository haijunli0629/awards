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
    arr_2d = np.asarray(arr_2d, dtype=np.float64)
    n_rows, n_cols = arr_2d.shape
    finite_mask = np.isfinite(arr_2d)
    if not np.any(finite_mask):
        return np.zeros((tgt_height, tgt_width), dtype=np.int32)
    if not np.all(finite_mask):
        _, nearest_idx = scipy.ndimage.distance_transform_edt(~finite_mask, return_indices=True)
        arr_filled = arr_2d[nearest_idx[0], nearest_idx[1]]
    else:
        arr_filled = arr_2d

    if n_rows == S2MetaUtil.CNT_5KM_ANGLE and n_cols == S2MetaUtil.CNT_5KM_ANGLE:
        tile_span_in_grid = 109800.0 / 5000.0  # 21.96
        y_tgt = (np.arange(tgt_height, dtype=np.float64) + 0.5) * (tile_span_in_grid / tgt_height)
        x_tgt = (np.arange(tgt_width, dtype=np.float64) + 0.5) * (tile_span_in_grid / tgt_width)
    else:
        y_tgt = np.linspace(0.0, n_rows - 1.0, tgt_height)
        x_tgt = np.linspace(0.0, n_cols - 1.0, tgt_width)

    yi = np.clip(np.rint(y_tgt).astype(np.intp), 0, n_rows - 1)
    xi = np.clip(np.rint(x_tgt).astype(np.intp), 0, n_cols - 1)
    arr_intp = arr_filled[np.ix_(yi, xi)]
    res = np.rint(arr_intp * ANGLE_SCALE).astype(np.int32)
    res[res < 0] = 0
    return res


def _interp2d_scalar_grid(arr_2d, tgt_width, tgt_height):
    """Interpolate a 2D 5 km angle grid over its full extent onto exact pixel centers."""
    arr_2d = np.asarray(arr_2d, dtype=np.float64)
    n_rows, n_cols = arr_2d.shape
    if n_rows < 2 or n_cols < 2:
        return None
    df = pd.DataFrame(data=arr_2d)
    valid_cnt_series = df.count(axis=1)
    idx_valid_cnt_first = valid_cnt_series.replace([0, 1], np.nan).first_valid_index()
    idx_valid_cnt_last = valid_cnt_series.replace([0, 1], np.nan).last_valid_index()
    if idx_valid_cnt_first is None or idx_valid_cnt_last is None:
        return None

    df_intp_row = df.copy()
    col_grid = np.arange(0, n_cols, dtype=np.float64)
    for idx in range(int(idx_valid_cnt_first), int(idx_valid_cnt_last) + 1):
        row_vals = arr_2d[idx]
        valid_mask = np.isfinite(row_vals)
        if np.sum(valid_mask) < 2:
            continue
        x = col_grid[valid_mask]
        y = row_vals[valid_mask]
        f = interpolate.interp1d(x, y, fill_value='extrapolate')
        df_intp_row.iloc[idx] = f(col_grid)

    df_intp_row_col = df_intp_row.copy()
    row_grid = np.arange(0, n_rows, dtype=np.float64)
    for i, col in enumerate(df_intp_row):
        col_vals = df_intp_row.iloc[:, i].to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(col_vals)
        n_valid = int(np.sum(valid_mask))
        if n_valid == 0:
            return None
        if n_valid == 1:
            df_intp_row_col[col] = col_vals[valid_mask][0]
        else:
            x = row_grid[valid_mask]
            y = col_vals[valid_mask]
            f = interpolate.interp1d(x, y, fill_value='extrapolate')
            df_intp_row_col[col] = f(row_grid)

    z = df_intp_row_col.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(z)):
        return None

    # Preserve the full 23x23 (0..110 km) grid instead of truncating index 22 and stretching 0..105 km across 109.8 km
    row_coords = np.arange(n_rows, dtype=np.float64)
    col_coords = np.arange(n_cols, dtype=np.float64)
    kx = min(3, n_rows - 1)
    ky = min(3, n_cols - 1)
    f = interpolate.RectBivariateSpline(row_coords, col_coords, z, kx=kx, ky=ky)

    if n_rows == S2MetaUtil.CNT_5KM_ANGLE and n_cols == S2MetaUtil.CNT_5KM_ANGLE:
        # Standard Sentinel-2 109.8 km tile on 5 km angle grid (grid nodes at 0, 5, ..., 110 km)
        tile_span_in_grid = 109800.0 / 5000.0  # 21.96
        y_tgt = (np.arange(tgt_height, dtype=np.float64) + 0.5) * (tile_span_in_grid / tgt_height)
        x_tgt = (np.arange(tgt_width, dtype=np.float64) + 0.5) * (tile_span_in_grid / tgt_width)
    else:
        y_tgt = np.linspace(0.0, n_rows - 1.0, tgt_height)
        x_tgt = np.linspace(0.0, n_cols - 1.0, tgt_width)
    return f(y_tgt, x_tgt)


def interp2d_as_int(arr_2d, tgt_width, tgt_height, is_azimuth=False):
    """ interpolate from 5km angles to target resolution (default: 10m); unwraps azimuths via (sin, cos) """
    arr_2d = np.asarray(arr_2d, dtype=np.float64)
    if is_azimuth:
        rad = np.deg2rad(arr_2d)
        sin_grid = np.sin(rad)
        cos_grid = np.cos(rad)
        sin_intp = _interp2d_scalar_grid(sin_grid, tgt_width, tgt_height)
        cos_intp = _interp2d_scalar_grid(cos_grid, tgt_width, tgt_height)
        if sin_intp is None or cos_intp is None:
            logger.warning("cannot use interp2d_as_int directly, try nearest_interp2d_as_int...")
            return nearest_interp2d_as_int(arr_2d, tgt_width, tgt_height)
        res_arr_2d = np.rad2deg(np.arctan2(sin_intp, cos_intp)) % 360.0
    else:
        res_arr_2d = _interp2d_scalar_grid(arr_2d, tgt_width, tgt_height)
        if res_arr_2d is None:
            logger.warning("cannot use interp2d_as_int directly, try nearest_interp2d_as_int...")
            return nearest_interp2d_as_int(arr_2d, tgt_width, tgt_height)

    nan_mask = np.isnan(res_arr_2d)
    res_arr_2d = np.where(nan_mask, 0.0, res_arr_2d)
    arr = np.rint(res_arr_2d * ANGLE_SCALE).astype(np.int32)
    arr[nan_mask] = 0
    return arr
