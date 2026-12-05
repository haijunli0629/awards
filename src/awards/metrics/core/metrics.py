#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/12/22 18:36
#
#

import logging
import math
from typing import List

import numba as nb
import numpy as np
import pandas as pd

from awards.common import const
from awards.common.img import ImgSpace
from awards.util import data_util, mpi_util, nb_util, rf_util

logger = logging.getLogger(__name__)

# stats between percentiles
STAT_DICT = {
    (const.M_P90, const.M_2ND_MAX): (const.M_AV90SMAX, const.M_STD90SMAX),
    (const.M_P75, const.M_2ND_MAX): (const.M_AV75SMAX, const.M_STD75SMAX),
    (const.M_P50, const.M_2ND_MAX): (const.M_AV50SMAX, const.M_STD50SMAX),
    (const.M_P25, const.M_P75): (const.M_AV2575, const.M_STD2575),
    (const.M_2ND_MIN, const.M_P50): (const.M_AVSMIN50, const.M_STDSMIN50),
    (const.M_2ND_MIN, const.M_P25): (const.M_AVSMIN25, const.M_STDSMIN25),
    (const.M_2ND_MIN, const.M_P10): (const.M_AVSMIN10, const.M_STDSMIN10),
}

PERCENTILES_DICT = {
    const.M_P10: 10,
    const.M_P25: 25,
    const.M_P50: 50,
    const.M_P75: 75,
    const.M_P90: 90,
}


@nb.jit(nopython=True, cache=True)
def _get_first_col_idx_by_vals(arr, vals):
    """
    get the idx in column dimension for given values
    @param arr: 2d-array
    @param vals: 1d-arry of values
    @return: the column index of a given value for each row
    """
    (n_row, n_col) = arr.shape
    out = np.empty((n_row,), dtype=np.int64)
    for i in range(n_row):
        row = arr[i]
        tgt_val = vals[i]
        cur_idx_min = 0
        cur_min = abs(row[0] - tgt_val)
        for j in range(n_col):
            tmp_min = abs(row[j] - tgt_val)
            if tmp_min < cur_min:
                cur_min = tmp_min
                cur_idx_min = j
        out[i] = int(cur_idx_min)
    return out


@nb.jit(nopython=True, cache=True)
def _ensure_lower_upper(lower, upper):
    if lower > upper:
        tmp = lower
        lower = upper
        upper = tmp
    return lower, upper


@nb.jit(nopython=True, cache=True)
def av_std_between(a_band, a_met_lower, a_met_upper, ddof=1):
    """
    calculate mean/std between lower/upper limits, for each row
    @param a_band: 2-D array
    @param a_met_lower: 1-D array of lower limit values for each row
    @param a_met_upper: 1-D array of upper limit values for each row
    @param ddof: ddof for std calculation
    @return:
    """
    (n_row, n_col) = a_band.shape
    out_av = np.empty((n_row,))
    out_std = np.empty((n_row,))
    for i in range(n_row):
        lower = a_met_lower[i]
        upper = a_met_upper[i]
        lower, upper = _ensure_lower_upper(lower, upper)
        row = a_band[i]
        row_filter = row[(row >= lower) & (row <= upper)]
        out_av[i] = np.nanmean(row_filter)
        # df.std default ddof=1, use N-1 for STD calculation
        # while np.nanstd default ddof=0, use N for STD calculation, there to make sure the consistency with df.std
        # we use ddof=1 (use N-1) for STD calculation
        std_val = nb_util.nan_std(a=row_filter, ddof=ddof)
        if np.isnan(std_val) and not np.isnan(out_av[i]):
            # when only 1 observation left, the std should be 0.
            std_val = 0.0
        out_std[i] = std_val
    return out_av, out_std


@nb.jit(nopython=True, cache=True)
def av_std_by_col_idx(a_band, a_idx_lower, a_idx_upper, ddof=1):
    """
    calculate mean/std for each row in a 2-d array,
    for each row, the mean/std will be calculated from the elements of row[idx_lower, idx_upper + 1]
    @param a_band: 2-D array
    @param a_idx_lower: 1-D array of lower column idx for each row
    @param a_idx_upper: 1-D array of upper column idx for each row
    @param ddof: ddof for std calculation
    @return:
        out_av: 1-D array of mean values for each row
        out_std: 1-D array of std values for each row
    """
    (n_row, n_col) = a_band.shape
    out_av = np.empty((n_row,))
    out_std = np.empty((n_row,))
    out_band_lower = np.empty((n_row,))
    out_band_upper = np.empty((n_row,))
    for i in range(n_row):
        lower = a_idx_lower[i]
        upper = a_idx_upper[i]
        if lower < 0 or upper < 0 or lower >= n_col or upper >= n_col:
            out_av[i] = np.nan
            out_std[i] = np.nan
            out_band_lower[i] = np.nan
            out_band_upper[i] = np.nan
            continue
        lower, upper = _ensure_lower_upper(lower, upper)
        row = a_band[i]
        row_filter = row[lower:upper + 1]
        out_av[i] = np.nanmean(a=row_filter)
        # df.std default ddof=1, use N-1 for STD calculation
        # while np.nanstd default ddof=0, use N for STD calculation, there to make sure the consistency with df.std
        # we use ddof=1 (use N-1) for STD calculation
        std_val = nb_util.nan_std(a=row_filter, ddof=ddof)
        if np.isnan(std_val) and not np.isnan(out_av[i]):
            std_val = 0.0
        out_std[i] = std_val
        # get the band values corresponding to the VI stats
        out_band_lower[i] = row[lower]
        out_band_upper[i] = row[upper]
    return out_av, out_std, out_band_lower, out_band_upper


@nb.jit(nopython=True, cache=True)
def reset_arr_by_idx(arr_idx, arr_val):
    (n_row, n_col) = arr_val.shape
    out = np.empty((n_row, n_col))
    for i in range(n_row):
        for j in range(n_col):
            cur_col_idx = arr_idx[i][j]
            if math.isnan(cur_col_idx) or cur_col_idx < 0:
                out[i][j] = np.nan
            else:
                out[i][j] = arr_val[i][cur_col_idx]
    return out


# https://krstn.eu/np.nanpercentile()-there-has-to-be-a-faster-way/
def _nan_percentile_with_idx(arr, q):
    """
    faster calculate percentiles when NaN exists
    @param arr: 3d-array, e.g., (3, 4000, 4000) 3 intervals of height (4000) and width (4000)
    @param q: percentiles to be calculated, could be a number or a list of numbers
    @return:
    """
    # work on a copy so caller arrays/views are never mutated in-place
    arr = np.array(arr, dtype=np.float64, copy=True)
    # valid (non NaN) observations along the first axis
    valid_obs = np.sum(np.isfinite(arr), axis=0)
    if np.any(valid_obs > 0):
        max_val = np.nanmax(arr)  # replace NaN with maximum
        arr[np.isnan(arr)] = max_val
    else:
        arr[:] = 0.0
    arr = np.sort(arr, axis=0)  # sort - former NaNs will move to the end
    valid_obs_safe = np.maximum(valid_obs, 1)

    # loop over requested quantiles
    if type(q) is list:
        qs = []
        qs.extend(q)
    elif type(q) is np.ndarray:
        qs = q
    else:
        qs = [q]

    out_arr_per = []
    out_arr_per_idx = []
    for i in range(len(qs)):
        quant = qs[i]
        # desired position as well as floor and ceiling of it
        k_arr = (valid_obs_safe - 1) * (quant / 100.0)
        f_arr = np.floor(k_arr).astype(np.int32)
        c_arr = np.ceil(k_arr).astype(np.int32)
        fc_equal_k_mask = f_arr == c_arr

        # linear interpolation (like numpy percentile) takes the fractional part of desired position
        floor_val = _zvalue_from_index(arr=arr, ind=f_arr) * (c_arr - k_arr)
        ceil_val = _zvalue_from_index(arr=arr, ind=c_arr) * (k_arr - f_arr)
        quant_arr = floor_val + ceil_val

        # if floor == ceiling take floor value
        quant_arr[fc_equal_k_mask] = _zvalue_from_index(arr=arr, ind=k_arr.astype(np.int32))[fc_equal_k_mask]
        quant_arr[valid_obs == 0] = np.nan

        # get the corresponding index of the closest value to percentiles values, which will be used to retrieve band
        #   values (based on NDVI ranking) later
        # arr: 3-d array, quant_arr: 2-d array
        quant_arr_idx = np.argmin(abs(arr - quant_arr), axis=0)

        out_arr_per.append(quant_arr)
        out_arr_per_idx.append(quant_arr_idx)
    return np.array(out_arr_per), np.array(out_arr_per_idx)


# https://krstn.eu/np.nanpercentile()-there-has-to-be-a-faster-way/
def _nan_percentile(arr, q, interpolation='nearest'):
    """
    faster calculate percentiles when NaN exists
    @param arr: 3d-array, e.g., (3, 4000, 4000) 3 intervals of height (4000) and width (4000)
    @param q: percentiles to be calculated, could be a number or a list of numbers
    @return:
    """
    # work on a copy so caller arrays/views are never mutated in-place
    arr = np.array(arr, dtype=np.float64, copy=True)
    # valid (non NaN) observations along the first axis
    valid_obs = np.sum(np.isfinite(arr), axis=0)
    if np.any(valid_obs > 0):
        max_val = np.nanmax(arr)  # replace NaN with maximum
        arr[np.isnan(arr)] = max_val
    else:
        arr[:] = 0.0
    arr = np.sort(arr, axis=0)  # sort - former NaNs will move to the end
    valid_obs_safe = np.maximum(valid_obs, 1)

    # loop over requested quantiles
    if type(q) is list:
        qs = []
        qs.extend(q)
    elif type(q) is np.ndarray:
        qs = q
    else:
        qs = [q]

    out_arr_per = []
    for i in range(len(qs)):
        quant = qs[i]
        # desired position as well as floor and ceiling of it
        k_arr = (valid_obs_safe - 1) * (quant / 100.0)
        nearest_arr = np.around(k_arr).astype(np.int32)
        f_arr = np.floor(k_arr).astype(np.int32)
        c_arr = np.ceil(k_arr).astype(np.int32)
        fc_equal_k_mask = f_arr == c_arr

        if interpolation == 'linear':
            floor_val = _zvalue_from_index(arr=arr, ind=f_arr) * (c_arr - k_arr)
            ceil_val = _zvalue_from_index(arr=arr, ind=c_arr) * (k_arr - f_arr)
            quant_arr = floor_val + ceil_val
            quant_arr[fc_equal_k_mask] = _zvalue_from_index(arr=arr, ind=f_arr)[fc_equal_k_mask]
        elif interpolation == 'nearest':
            quant_arr = _zvalue_from_index(arr=arr, ind=nearest_arr)
        elif interpolation == 'lowest':
            quant_arr = _zvalue_from_index(arr=arr, ind=f_arr)
        elif interpolation == 'highest':
            quant_arr = _zvalue_from_index(arr=arr, ind=c_arr)
        else:
            raise ValueError(f"unsupported interpolation method: {interpolation}")

        quant_arr[valid_obs == 0] = np.nan
        out_arr_per.append(quant_arr)
    return np.array(out_arr_per)


@nb.jit(nopython=True, cache=True)
def _zvalue_from_index(arr, ind):
    """private helper function to work around the limitation of np.choose() by employing np.take()
    arr has to be a 3D array
    ind has to be a 2D array containing values for z-indicies to take from arr
    See: http://stackoverflow.com/a/32091712/4169585
    This is faster and more memory efficient than using the ogrid based solution with fancy indexing.
    """
    # get number of columns and rows
    _, nC, nR = arr.shape

    # get linear indices and extract elements with np.take()
    idx = nC * nR * ind + np.arange(nC * nR).reshape((nC, nR))
    val = np.take(arr, idx)
    return val


@nb.jit(nopython=True, cache=True)
def _get_arr_smax_smin_numba(arr):
    """ it slower than the original implementation of pandas df"""
    (n_row, n_col) = arr.shape
    out_smax = np.empty((n_row,))
    out_smin = np.empty((n_row,))

    for i in range(n_row):
        row = arr[i]
        row = row[~np.isnan(row)]
        row_asc = np.sort(row)
        row_desc = -np.sort(-row)
        smax = row_asc[:2][-1:][0]
        smin = row_desc[:2][-1:][0]
        out_smax[i] = smax
        out_smin[i] = smin
    return out_smax, out_smin


def get_arr_nmax_nmin(df: pd.DataFrame, nth=2):
    # sort to get the 2nd max
    logger.info("metrics.calc_met_band 2nd max/min...")
    return data_util.get_arr_nmax_nmin(df, nth)


def _get_arr_smax_smin_bak(df: pd.DataFrame):
    # sort to get the 2nd max
    arr_vals = df.to_numpy()
    logger.info("metrics.calc_met_band 2nd max/min...")
    # https://stackoverflow.com/questions/35038675/reverse-sort-of-numpy-array-with-nan-values
    df_desc = pd.DataFrame(-np.sort(-arr_vals), df.index, df.columns)
    arr_smax = df_desc.iloc[:, :2].iloc[:, -1:].values[:, 0]
    # sort to get the 2nd min
    df_asc = pd.DataFrame(np.sort(arr_vals), df.index, df.columns)
    arr_smin = df_asc.iloc[:, :2].iloc[:, -1:].values[:, 0]
    return arr_smax, arr_smin, None, None


def calc_met_band(df, invalid_data: List = None, height=None, width=None):
    logger.info("metrics.calc_met_band...")
    df_band = nb_util.replace_df(df, invalid_data, np.nan)
    all_nan_idx = df_band[df_band.isnull().all(axis=1)].index

    # sort to get the 2nd max
    arr_smax, arr_smin, arr_smax_idx, arr_smin_idx = get_arr_nmax_nmin(df_band, nth=2)

    logger.info("get percentiles/2nd-max/2nd-min stats values...")
    # we don't use df.median() and df.quantile() because they are much slower than the numpy methods
    # by default, to_numpy() is just a view of the original dataframe, which means the alteration in the array will be
    # reflected as the same alteration in the original dataframe!! the option of "copy=True" could be used to ensure a
    # copy of data, but it's expensive.
    arr_band_vals = df_band.to_numpy()
    df_band_met = pd.DataFrame(index=df_band.index)
    df_band_met[const.M_2ND_MAX] = arr_smax
    df_band_met[const.M_2ND_MIN] = arr_smin

    logger.info("get percentiles/2nd-max/2nd-min stats values 3d...")
    arr_band_vals_3d = np.reshape(arr_band_vals.copy().T, (-1, height, width))
    out_arr_per = _nan_percentile(arr_band_vals_3d, q=list(PERCENTILES_DICT.values()))
    logger.info("get percentiles/2nd-max/2nd-min stats values 3d done...")

    # percentiles
    size = height * width
    i = 0
    for key, val in PERCENTILES_DICT.items():
        df_band_met[key] = np.reshape(out_arr_per[i], (size,)).round()
        i += 1

    df_stat = df_band_met.copy()

    logger.info("cal av/std stats groups...")
    for stat_key, stat_value in STAT_DICT.items():
        # stat_key = list(stat_key)  # eg: (const.M_P90, const.M_2ND_MAX)
        logger.info(f"stat_key: {stat_key}, stat_value: {stat_value}")
        a_lower = df_band_met[stat_key[0]].to_numpy()
        a_upper = df_band_met[stat_key[1]].to_numpy()

        av, std = av_std_between(arr_band_vals, a_lower, a_upper)
        df_stat[stat_value[0]] = av.round()
        df_stat[stat_value[1]] = std.round()

    df_stat[const.M_AMPSMAXSMIN] = df_band_met[const.M_2ND_MAX] - df_band_met[const.M_2ND_MIN]
    df_stat[const.M_AMP7525] = df_band_met[const.M_P75] - df_band_met[const.M_P25]
    df_stat[const.M_AMPSMAX75] = df_band_met[const.M_2ND_MAX] - df_band_met[const.M_P75]
    df_stat[const.M_AMPSMAX50] = df_band_met[const.M_2ND_MAX] - df_band_met[const.M_P50]
    df_stat[const.M_AMP50SMIN] = df_band_met[const.M_P50] - df_band_met[const.M_2ND_MIN]
    df_stat[const.M_AMP25SMIN] = df_band_met[const.M_P25] - df_band_met[const.M_2ND_MIN]

    # ---------- reset NoData for all-nan pixels
    df_stat.loc[all_nan_idx] = np.full((len(df_stat.columns), ), const.Int16_NoData, dtype=np.int16)

    logger.info("metrics.calc_met_band done...")
    return df_stat.round()  # round to integer


class BandViPair:
    def __init__(self, band, vi):
        self.band = band
        self.vi = vi

    def _is_valid_operand(self, other):
        return (hasattr(other, "band") and hasattr(other, "vi"))

    def __eq__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.vi, self.band) == (other.vi, other.band)

    def __lt__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.vi, self.band) < (other.vi, other.band)

    def __le__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.vi, self.band) <= (other.vi, other.band)

    def __gt__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.vi, self.band) > (other.vi, other.band)

    def __ge__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.vi, self.band) >= (other.vi, other.band)


def get_col_idx_by_vals_bak(df, vals):
    """ get the idx in column dimension for given values """
    df_trans = (df.T - vals).abs().reset_index(drop=True)  # Transpose df to get idx of columns
    col_idx = df_trans.idxmin().values
    return col_idx


def calc_all(df_band: pd.DataFrame, invalid_data: List = None, height=None, width=None,
             arr_sorted_vi_idx=None, df_all_idx: pd.DataFrame=None, vi="NDVI", with_vi_rank=True):
    df_stat_band = calc_met_band(df_band, invalid_data, height, width)

    if with_vi_rank:
        df_stat_vi_rank = calc_met_band_vi_rank_by_idx(df_band, arr_sorted_vi_idx, df_all_idx, invalid_data, vi)
    else:
        df_stat_vi_rank = None

    # TMP CODE
    # outdir = r"Z:\data\HLS.out\test.stat.C30.med.deg.fill.met.tmp.N40W100.nodata.fix.batch\2021.01-2021.52\N40W100\CF_1_Week"
    # file_util.mkdir(outdir)
    # df_band.head(1000).to_csv(f"{outdir}/df_band.csv", index=False, header=True, sep=',')
    # df_stat_band.head(1000).to_csv(f"{outdir}/df_stat_band.csv", index=False, header=True, sep=',')
    # df_stat_vi_rank.head(1000).to_csv(f"{outdir}/df_stat_vi_rank.csv", index=False, header=True, sep=',')
    # df_all_idx.head(1000).to_csv(f"{outdir}/df_all_idx.csv", index=False, header=True, sep=',')

    return df_stat_band, df_stat_vi_rank


def calc_met_band_vi_rank(df_band: pd.DataFrame, df_vi: pd.DataFrame, invalid_data: List = None, vi="NDVI"):
    logger.info(f"metrics.bands_vi_rank, vi: {vi} ...")
    df_band = df_band.replace(invalid_data, np.nan)
    df_vi = df_vi.replace(invalid_data, np.nan)
    all_nan_idx = df_band[df_band.isnull().all(axis=1)].index

    logger.info("sort vi and reset_arr_by_idx for band values...")
    arr_sorted_vi = np.sort(df_vi.to_numpy(), axis=1)  # sort VI in ascending order for each row, Nan will be at the last
    arr_sorted_vi_idx = np.argsort(df_vi.to_numpy(), axis=1)  # get corresponding idx for the sorted VI
    arr_sorted_band = reset_arr_by_idx(arr_sorted_vi_idx, df_band.to_numpy())  # retrieve corresponding band values

    df_sorted_vi = pd.DataFrame(data=arr_sorted_vi, columns=df_vi.columns)
    # df_sorted_band = pd.DataFrame(data=arr_sorted_band, columns=df_band.columns)

    # df_stat = pd.DataFrame(index=df_sorted_band.index)
    df_stat = pd.DataFrame(index=df_band.index)

    # -------------------------------------------------- get column idx of all metrics based on VI ranking
    logger.info("cal VI percentiles and get corresponding band values in groups...")
    df_all_idx = pd.DataFrame()
    df_vi_stat = pd.DataFrame()
    for key, val in PERCENTILES_DICT.items():  # percentiles
        logger.info(f"per_key: {key}, per_val: {val}, vi: {vi}")
        per_name = key
        per_val = val
        vals = nb_util.nan_percentile(a=arr_sorted_vi, q=per_val, axis=1).round()  # get quantile value in VI
        df_vi_stat[per_name] = vals
        arr_idx_per = _get_first_col_idx_by_vals(arr_sorted_vi, vals)  # get corresponding column idx in Band df
        df_all_idx[per_name] = arr_idx_per  # get corresponding column idx in Band df
        # band values corresponding to idx of the percentiles of VI
        df_stat[f"{per_name}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_per).round()

    logger.info("cal 2nd-max/2nd-min and corresponding band values...")
    # sort to get the 2nd max
    arr_vi_smax, arr_vi_smin, arr_vi_smax_idx, arr_vi_smin_idx = get_arr_nmax_nmin(df_sorted_vi, nth=2)
    df_vi_stat[const.M_2ND_MAX] = arr_vi_smax
    arr_idx_2nd_max = _get_first_col_idx_by_vals(arr_sorted_vi, arr_vi_smax)
    df_all_idx[const.M_2ND_MAX] = arr_idx_2nd_max
    df_stat[f"{const.M_2ND_MAX}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_2nd_max).round()

    # sort to get the 2nd min
    df_vi_stat[const.M_2ND_MIN] = arr_vi_smin
    arr_idx_2nd_min = _get_first_col_idx_by_vals(arr_sorted_vi, arr_vi_smin)
    df_all_idx[const.M_2ND_MIN] = arr_idx_2nd_min
    df_stat[f"{const.M_2ND_MIN}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_2nd_min).round()

    # ------------------------------------------------- get stats of bands after VI ranking
    logger.info(f"cal av/std stats based on VI ({vi}) ranking...")
    for stat_keys, stat_value in STAT_DICT.items():
        logger.info(f"get band av/std stats corresponding to VI idx, stat_key: {stat_keys}, stat_value: {stat_value}")
        stat_keys = list(stat_keys)  # eg: (const.M_P90, const.M_2ND_MAX)
        stat_key_1 = stat_keys[0]  # (const.M_P90, const.M_2ND_MAX)
        stat_key_2 = stat_keys[1]  # (const.M_P90, const.M_2ND_MAX)
        stat_col_1 = stat_value[0]  # (const.M_AV90SMAX, const.M_STD90SMAX)
        stat_col_2 = stat_value[1]  # (const.M_AV90SMAX, const.M_STD90SMAX)

        arr_col_idx_lower = df_all_idx[stat_key_1].to_numpy()
        arr_col_idx_upper = df_all_idx[stat_key_2].to_numpy()
        av, std, _, _ = av_std_by_col_idx(arr_sorted_band, arr_col_idx_lower, arr_col_idx_upper)
        df_stat[f"{stat_col_1}.{vi}"] = av.round()
        df_stat[f"{stat_col_2}.{vi}"] = std.round()

    logger.info("get amplitude stats corresponding to VI idx...")
    # amplitude
    df_stat[f"{const.M_AMPSMAXSMIN}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]
    df_stat[f"{const.M_AMP7525}.{vi}"] = df_stat[f"{const.M_P75}.{vi}"] - df_stat[f"{const.M_P25}.{vi}"]
    df_stat[f"{const.M_AMPSMAX75}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_P75}.{vi}"]
    df_stat[f"{const.M_AMPSMAX50}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_P50}.{vi}"]
    df_stat[f"{const.M_AMP50SMIN}.{vi}"] = df_stat[f"{const.M_P50}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]
    df_stat[f"{const.M_AMP25SMIN}.{vi}"] = df_stat[f"{const.M_P25}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]

    # ---------- reset NoData for all-nan pixels
    df_stat.loc[all_nan_idx] = np.full((len(df_stat.columns), ), const.Int16_NoData, dtype=np.int16)

    return df_stat.round()


def calc_met_band_vi_rank_by_idx(df_band: pd.DataFrame, arr_sorted_vi_idx, df_all_idx: pd.DataFrame,
                                 invalid_data: List = None, vi="ndvi"):
    logger.info(f"metrics.calc_met_band_vi_rank_by_idx, vi: {vi} ...")
    df_band = nb_util.replace_df(df_band, invalid_data, np.nan)
    invalid_vi_mask = (df_all_idx < 0).any(axis=1)
    all_nan_idx = df_band[df_band.isnull().all(axis=1) | invalid_vi_mask.to_numpy()].index

    logger.info("sort vi and reset_arr_by_idx for band values...")
    arr_sorted_band = reset_arr_by_idx(arr_sorted_vi_idx, df_band.to_numpy())  # retrieve corresponding band values

    df_sorted_band = pd.DataFrame(data=arr_sorted_band, columns=df_band.columns)
    df_stat = pd.DataFrame(index=df_sorted_band.index)

    # -------------------------------------------------- get column idx of all metrics based on VI ranking
    logger.info("get band values in groups corresponding to percentiles of VI by df_all_idx...")
    for key, val in PERCENTILES_DICT.items():  # percentiles
        logger.info(f"per_key: {key}, per_val: {val}, vi: {vi}")
        per_name = key
        arr_idx_per = df_all_idx[per_name].to_numpy()  # get corresponding column idx in Band df
        # band values corresponding to idx of the percentiles of VI
        df_stat[f"{per_name}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_per).round()

    logger.info("get band values corresponding to 2nd-max/2nd-min of VI by df_all_idx...")
    arr_idx_2nd_max = df_all_idx[const.M_2ND_MAX].to_numpy()
    df_stat[f"{const.M_2ND_MAX}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_2nd_max).round()

    # sort to get the 2nd min
    arr_idx_2nd_min = df_all_idx[const.M_2ND_MIN].to_numpy()
    df_stat[f"{const.M_2ND_MIN}.{vi}"] = nb_util.retrieve_val_by_col_idx(arr_sorted_band, arr_idx_2nd_min).round()

    # ------------------------------------------------- get stats of bands after VI ranking
    logger.info(f"get av/std stats corresponding to VI ({vi}) by df_all_idx...")
    for stat_keys, stat_value in STAT_DICT.items():
        logger.info(f"get band av/std stats corresponding to VI idx, stat_key: {stat_keys}, stat_value: {stat_value}")
        stat_keys = list(stat_keys)  # eg: (const.M_P90, const.M_2ND_MAX)
        stat_key_1 = stat_keys[0]  # (const.M_P90, const.M_2ND_MAX)
        stat_key_2 = stat_keys[1]  # (const.M_P90, const.M_2ND_MAX)
        stat_col_1 = stat_value[0]  # (const.M_AV90SMAX, const.M_STD90SMAX)
        stat_col_2 = stat_value[1]  # (const.M_AV90SMAX, const.M_STD90SMAX)

        arr_col_idx_lower = df_all_idx[stat_key_1].to_numpy()
        arr_col_idx_upper = df_all_idx[stat_key_2].to_numpy()
        av, std, _, _ = av_std_by_col_idx(arr_sorted_band, arr_col_idx_lower, arr_col_idx_upper)
        df_stat[f"{stat_col_1}.{vi}"] = av.round()
        df_stat[f"{stat_col_2}.{vi}"] = std.round()

    logger.info("get amplitude stats corresponding to VI idx...")
    # amplitude
    df_stat[f"{const.M_AMPSMAXSMIN}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]
    df_stat[f"{const.M_AMP7525}.{vi}"] = df_stat[f"{const.M_P75}.{vi}"] - df_stat[f"{const.M_P25}.{vi}"]
    df_stat[f"{const.M_AMPSMAX75}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_P75}.{vi}"]
    df_stat[f"{const.M_AMPSMAX50}.{vi}"] = df_stat[f"{const.M_2ND_MAX}.{vi}"] - df_stat[f"{const.M_P50}.{vi}"]
    df_stat[f"{const.M_AMP50SMIN}.{vi}"] = df_stat[f"{const.M_P50}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]
    df_stat[f"{const.M_AMP25SMIN}.{vi}"] = df_stat[f"{const.M_P25}.{vi}"] - df_stat[f"{const.M_2ND_MIN}.{vi}"]

    # TMP CODE
    # outdir = r"Z:\data\HLS.out\test.stat.C30.med.deg.fill.met.tmp.N40W100.nodata.fix.batch\2021.01-2021.52\N40W100\CF_1_Week"
    # file_util.mkdir(outdir)
    # df_sorted_band.head(1000).to_csv(f"{outdir}/df_sorted_band.csv", index=False, header=True, sep=',')

    # ---------- reset NoData for all-nan pixels
    df_stat.loc[all_nan_idx] = np.full((len(df_stat.columns), ), const.Int16_NoData, dtype=np.int16)

    return df_stat.round()


def get_band_vi_rank_idx(df_vi: pd.DataFrame, invalid_data: List = None, height=None, width=None):
    logger.info("metrics.get_band_vi_rank_idx nb_util...")
    df_vi = nb_util.replace_df(df_vi, invalid_data, np.nan)
    all_nan_idx = df_vi[df_vi.isnull().all(axis=1)].index

    logger.info("sort vi and reset_arr_by_idx for band values...")
    arr_sorted_vi = np.sort(df_vi.to_numpy(), axis=1)  # sort VI in ascending order for each row, Nan will be at the last
    arr_sorted_vi_idx = np.argsort(df_vi.to_numpy(), axis=1)  # get corresponding idx for the sorted VI
    df_sorted_vi = pd.DataFrame(data=arr_sorted_vi, columns=df_vi.columns)

    # -------------------------------------------------- get column idx of all metrics based on VI ranking
    logger.info("cal VI percentiles and get corresponding column idx in groups...")
    df_all_idx = pd.DataFrame(index=df_vi.index)
    df_vi_stat = pd.DataFrame(index=df_vi.index)

    # slower than other options
    # logger.info("get percentiles/2nd-max/2nd-min stats values 3d...")
    # # numpy doc: This will be a new view object if possible; otherwise, it will be a copy.
    # # the 3d will be a new object (not a new copy), changes in _nan_percentile() will be applied to the original
    # # 1-d array, i.e., arr_sorted_vi
    # arr_band_vals_3d = np.reshape(arr_sorted_vi.copy().T, (-1, height, width))
    # out_arr_per, out_arr_per_idx = _nan_percentile(arr_band_vals_3d, q=list(PERCENTILES_DICT.values()))
    # logger.info("get percentiles/2nd-max/2nd-min stats values 3d done...")

    logger.info("get percentiles/2nd-max/2nd-min stats values 3d ...")
    arr_band_vals_3d = np.reshape(arr_sorted_vi.copy().T, (-1, height, width))
    out_arr_per = _nan_percentile(arr_band_vals_3d, q=list(PERCENTILES_DICT.values()))
    size = height * width
    i = 0
    for key, val in PERCENTILES_DICT.items():  # percentiles
        vals = np.reshape(out_arr_per[i], (size,))
        df_vi_stat[key] = vals
        arr_idx_per = _get_first_col_idx_by_vals(arr_sorted_vi, vals)  # get corresponding column idx in Band df
        df_all_idx[key] = arr_idx_per  # get corresponding column idx in Band df
        i += 1
    logger.info("get percentiles/2nd-max/2nd-min stats values 3d done ...")

    # slower option
    # logger.info("get percentiles/2nd-max/2nd-min stats values nb_util...")
    # for key, val in PERCENTILES_DICT.items():  # percentiles
    #     per_name = key
    #     per_val = val
    #     vals = nb_util.nan_percentile(a=arr_sorted_vi, q=per_val, axis=1)  # get quantile value in VI
    #     df_vi_stat[per_name] = vals
    #     arr_idx_per = _get_first_col_idx_by_vals(arr_sorted_vi, vals)  # get corresponding column idx in Band df
    #     df_all_idx[per_name] = arr_idx_per  # get corresponding column idx in Band df
    # logger.info("get percentiles/2nd-max/2nd-min stats values nb_util done ...")

    logger.info("cal 2nd-max/2nd-min...")
    arr_vi_smax, arr_vi_smin, arr_vi_smax_idx, arr_vi_smin_idx = get_arr_nmax_nmin(df_sorted_vi, nth=2)

    df_vi_stat[const.M_2ND_MAX] = arr_vi_smax
    arr_idx_2nd_max = _get_first_col_idx_by_vals(arr_sorted_vi, arr_vi_smax)
    df_all_idx[const.M_2ND_MAX] = arr_idx_2nd_max

    df_vi_stat[const.M_2ND_MIN] = arr_vi_smin
    arr_idx_2nd_min = _get_first_col_idx_by_vals(arr_sorted_vi, arr_vi_smin)
    df_all_idx[const.M_2ND_MIN] = arr_idx_2nd_min

    # ---------- reset NoData for all-nan pixels
    # reset nodata for df_vi_stat
    df_vi_stat.loc[all_nan_idx] = np.full((len(df_vi_stat.columns), ), const.Int16_NoData, dtype=np.int16)

    # reset nodata for df_all_idx
    df_all_idx.loc[all_nan_idx] = np.full((len(df_all_idx.columns), ), const.Int16_NoData, dtype=np.int16)

    # reset nodata for df_sorted_vi_idx
    df_sorted_vi_idx = pd.DataFrame(index=df_vi.index, data=arr_sorted_vi_idx)
    df_sorted_vi_idx.loc[all_nan_idx] = np.full((len(df_sorted_vi_idx.columns), ), const.Int16_NoData, dtype=np.int16)
    arr_sorted_vi_idx = df_sorted_vi_idx.to_numpy()  # reassign the array

    # TMP CODE
    # outdir = r"Z:\data\HLS.out\test.stat.C30.med.deg.fill.met.tmp.N40W100.nodata.fix.batch\2021.01-2021.52\N40W100\CF_1_Week"
    # file_util.mkdir(outdir)
    # df_sorted_vi.head(1000).to_csv(f"{outdir}/df_sorted_vi.csv", index=False, header=True, sep=',')
    # df_vi_stat.head(1000).to_csv(f"{outdir}/df_vi_stat.csv", index=False, header=True, sep=',')

    return arr_sorted_vi_idx, df_all_idx, df_vi_stat


def calc_vi_info_dict(vi_img_space: ImgSpace,
                      batch_size_in_height=None, batch_size_in_width=None,
                      invalid_data: List = None, with_invalid=False):
    logger.info("metrics_in_batch_vi_info...")
    # ==================== read basic info, prepare for mpi running
    info = vi_img_space.info
    width = info.width
    height = info.height
    if batch_size_in_height is None:
        batch_size_in_height = height
    if batch_size_in_width is None:
        batch_size_in_width = width

    # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
    n_batch_height = math.ceil(height / batch_size_in_height)
    n_batch_width = math.ceil(width / batch_size_in_width)  # number of batches
    n_batch = n_batch_height * n_batch_width  # number of batches

    rank_size = 1
    rank = 0
    batch_idx_in_rank = mpi_util.cal_batch_idx_2d_in_rank(n_batch, n_batch_height, n_batch_width, rank_size, rank)

    logger.info("read vi img_space...")
    i = 0
    cnt = len(batch_idx_in_rank)
    dict_idx_vi_tup = {}
    dict_val_tup_list_vi_stat = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("metrics_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        df_vi = vi_img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_vi)

        # we don't remove rows with all Nan where, otherwise, the reshape from 3d array to 2d array will cause errors
        #  due to inconsistent size
        # df_vi = _mpi_band.validate_df_input(df_vi, invalid_data)  # remove rows with all Nan
        arr_input_idx = df_vi.index  # initial index

        arr_sorted_vi_idx, df_all_idx, df_vi_stat = get_band_vi_rank_idx(
            df_vi, invalid_data, ysize, xsize)
        dict_idx_vi_tup[idx.idx] = (df_vi, arr_sorted_vi_idx, df_all_idx, df_vi_stat)

        # bands corresponding to ranked VI
        for col in df_vi_stat:
            tmp_comp_val = df_vi_stat[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=np.int16)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list_vi_stat.keys():
                tmp_tup_list = dict_val_tup_list_vi_stat[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list_vi_stat = {**dict_val_tup_list_vi_stat, col: tmp_tup_list}

    return dict_idx_vi_tup, dict_val_tup_list_vi_stat


def calc_metrics_all_in_batch(img_space: ImgSpace, dict_vi_info: dict, batch_idx_in_rank, batch_size_in_height,
                              batch_size_in_width, with_invalid=False, vi="NDVI", with_vi_rank=True,
                              invalid_data: List = None):
    info = img_space.info
    width = info.width
    height = info.height
    nodata = [int(info.nodata)] if invalid_data is None else list(invalid_data)

    i = 0
    cnt = len(batch_idx_in_rank)
    # a list of BatchIdx2D
    logger.info(f"metrics_in_batch, {batch_idx_in_rank}")
    dict_val_tup_list_band = {}
    dict_val_tup_list_vi_rank = {}
    for idx in batch_idx_in_rank:
        i += 1
        xoff = int(batch_size_in_width * idx.col_idx)
        yoff = int(batch_size_in_height * idx.row_idx)
        xsize = min(batch_size_in_width, width - xoff)  # deal with the last batch rows
        ysize = min(batch_size_in_height, height - yoff)  # deal with the last batch rows
        logger.info("metrics_in_batch, %s/%s, xoff: %s, yoff: %s, "
                    "xsize: %s, ysize: %s, batch_size_in_width: %s, batch_size_in_height: %s" %
                    (i, cnt, xoff, yoff, xsize, ysize, batch_size_in_width, batch_size_in_height))
        # input
        logger.info("read band img_space...")
        df_band = img_space.read_as_df(xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize, with_invalid=with_invalid)
        ini_rows = len(df_band)

        # we don't remove rows with all Nan where, otherwise, the reshape from 3d array to 2d array will cause errors
        #  due to inconsistent size
        # df_band = _mpi_band.validate_df_input(df_band, invalid_data)  # remove rows with all Nan
        arr_input_idx = df_band.index  # initial index

        logger.info(f"get vi info tuple from dict for idx {idx.idx}...")
        df_vi, arr_sorted_vi_idx, df_all_idx, df_vi_stat = dict_vi_info.get(idx.idx)
        if len(df_vi) != len(arr_input_idx):
            raise ValueError(f"the length of df_vi ({len(df_vi)}) != the length of df_band ({len(df_band)}), "
                             f"after _mpi_band.validate_df_input")

        tmp_df_stat_band, tmp_df_stat_vi_rank = calc_all(
            df_band, nodata, ysize, xsize, arr_sorted_vi_idx, df_all_idx, vi, with_vi_rank)

        # TMP CODE
        # outdir = r"Z:\data\HLS.out\test.stat.C30.med.deg.fill.met.tmp.N40W100.nodata.fix.batch\2021.01-2021.52\N40W100\CF_1_Week"
        # file_util.mkdir(outdir)
        # df_band.head(1000).to_csv(f"{outdir}/df_band.csv", index=False, header=True, sep=',')
        # df_vi.head(1000).to_csv(f"{outdir}/df_vi.csv", index=False, header=True, sep=',')
        # df_all_idx.head(1000).to_csv(f"{outdir}/df_all_idx.csv", index=False, header=True, sep=',')

        for col in tmp_df_stat_band:
            tmp_comp_val = tmp_df_stat_band[col].to_numpy()
            # restore composite values
            restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                     nodata=const.Int16_NoData, dtype=info.dtype)

            tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
            if col in dict_val_tup_list_band.keys():
                tmp_tup_list = dict_val_tup_list_band[col]
            else:
                tmp_tup_list = []
            tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
            # there is a val_tup_list for each stat column, updates after each batch
            dict_val_tup_list_band = {**dict_val_tup_list_band, col: tmp_tup_list}

        if with_vi_rank:
            # bands corresponding to ranked VI
            for col in tmp_df_stat_vi_rank:
                tmp_comp_val = tmp_df_stat_vi_rank[col].to_numpy()
                # restore composite values
                restored_comp_val = rf_util.restore_pred(ini_rows, tmp_comp_val, arr_input_idx,
                                                         nodata=const.Int16_NoData, dtype=np.int16)

                tmp_comp_val_2d = np.reshape(restored_comp_val, (ysize, xsize))
                if col in dict_val_tup_list_vi_rank.keys():
                    tmp_tup_list = dict_val_tup_list_vi_rank[col]
                else:
                    tmp_tup_list = []
                tmp_tup_list.append((idx.idx, xoff, yoff, tmp_comp_val_2d))
                # there is a val_tup_list for each stat column, updates after each batch
                dict_val_tup_list_vi_rank = {**dict_val_tup_list_vi_rank, col: tmp_tup_list}

    return dict_val_tup_list_band, dict_val_tup_list_vi_rank
