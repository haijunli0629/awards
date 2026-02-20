#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2023/01/05 15:53
#
#

import logging
import math
import warnings

import numba as nb
import numpy as np
import pandas as pd
from numba.core.errors import NumbaDeprecationWarning, NumbaPendingDeprecationWarning
from numba.typed import List
from numpy import isnan

from awards.common import const

warnings.simplefilter('ignore', category=NumbaDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPendingDeprecationWarning)
logger = logging.getLogger(__name__)


# https://stackoverflow.com/questions/60015245/numpy-nanpercentile-is-extremely-slow
@nb.jit(nopython=True, cache=True)
def nan_percentile_1d(a, q):
    return np.nanpercentile(a, q)


def nan_percentile_1d_with_method(a, q, method='nearest'):
    return np.nanpercentile(a, q, method=method)


# https://stackoverflow.com/questions/60015245/numpy-nanpercentile-is-extremely-slow
@nb.jit(nopython=True, cache=True)
def nan_percentile(a, q, axis=0):
    """Faster implementation of np.nanpercentile

    This implementation always takes the percentile along axis 0.
    Uses numba to speed up the calculation by more than 7x.

    Function is equivalent to np.nanpercentile(arr, <percentiles>, axis=0)

    Params:
        a (np.array): Array to calculate percentiles for
        q : percentile to calculate
        axis: 0 default in column

    Returns:
        (np.array) Array in axis

    """
    (n_row, n_col) = a.shape
    out = None
    if axis == 0:
        out = np.empty((n_col,))
        for i in range(n_col):
            out[i] = np.nanpercentile(a[:, i], q, interpolation='nearest')
    elif axis == 1:
        out = np.empty((n_row,))
        for i in range(n_row):
            out[i] = np.nanpercentile(a[i, :], q, interpolation='nearest')
    else:
        raise ValueError("unknown axis")
    return out


@nb.jit(nopython=True, cache=True)
def sort_1d(a, asc=True):
    if asc:
        return np.sort(a)
    else:
        return -np.sort(-a)


@nb.jit(nopython=True, cache=True)
def nan_median_1d(a):
    return np.nanmedian(a)


@nb.jit(nopython=True, cache=True)
def nan_median(a, axis=0):
    """
    Params:
        a (np.array): Array to calculate percentiles for
        axis: 0 default in column

    Returns:
        (np.array) Array in axis

    """
    (n_row, n_col) = a.shape
    # out = None
    if axis == 0:
        out = np.empty((n_col,))
        for i in range(n_col):
            out[i] = np.nanmedian(a[:, i])
    elif axis == 1:
        out = np.empty((n_row,))
        for i in range(n_row):
            out[i] = np.nanmedian(a[i, :])
    else:
        raise ValueError("unknown axis")
    return out


@nb.jit(nopython=True, cache=True)
def retrieve_val_by_col_idx(a_band, a_idx):
    """
    retrieve a value given a column index, for each row in a 2-d array,
    for each row, the value will be retrieved from the given column idx, e.g., row[idx]
    @param a_band: 2-D array
    @param a_idx: 1-D array of column idx for each row
    @return:
        out: 1-D array of retrieved values for each row
    """
    (n_row, n_col) = a_band.shape
    out = np.empty((n_row,))
    for i in range(n_row):
        idx = a_idx[i]
        row = a_band[i]
        out[i] = row[idx]
    return out


@nb.jit(nopython=True, cache=True)
def nan_std(a, ddof=0):
    """ support the ddof argument for np.nanstd() """
    m = np.nanmean(a)  # Compute the mean
    # Compute the sum of square diffs
    ssd = 0.0
    count = 0
    for view in np.nditer(a):
        v = view.item()
        if not isnan(v):
            val = (v.item() - m)
            ssd += np.real(val * np.conj(val))
            count += 1
    if ddof:
        count = count - ddof
    if count <= 0:
        return np.nan
    # np.divide() doesn't raise ZeroDivisionError
    var = np.divide(ssd, count)
    std = np.sqrt(var)
    return std


@nb.jit(nopython=True, cache=True)
def days_of_year(year):
    """Return True for leap years, False for non-leap years."""
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if leap:
        return 366
    else:
        return 365


@nb.jit(nopython=True, cache=True)
def _is_mixed_qa(arr, qa_clear=const.QA_CLEAR, qa_ha=const.QA_HA):
    """
    if a row contains clear/ha QA code both
    @param arr:
    @param qa_clear:
    @param qa_ha:
    @return:
    """
    clear = False
    ha = False
    for n in arr:
        if math.isnan(n):
            continue
        elif n == qa_clear:
            clear = True
        elif n == qa_ha:
            ha = True
    return clear and ha


@nb.jit(nopython=True, cache=True)
def is_in(arr, val):
    res = False
    for n in arr:
        if math.isnan(n):
            continue
        elif n == val:
            res = True
            break
    return res


@nb.jit(nopython=True, cache=True)
def is_nan_all(arr):
    res = False
    for n in arr:
        if math.isnan(n):
            res = True
        else:
            res = False
            break
    return res


@nb.jit(nopython=True, cache=True)
def mask_by_qa(arr, arr_qa, qa_clear=const.QA_CLEAR, qa_ha=const.QA_HA):
    """
    for each row (timeseries pixels), if clear/ha obs exist both, we will mask out the ha obs. as NaN
        note: the nodata value in arr/arr_qa should be replaced as Nan before this calling function
    @param arr:
    @param arr_qa:
    @param qa_clear:
    @param qa_ha:
    @return:
    """
    (n_row, n_col) = arr.shape
    out_arr = arr
    for i in range(0, n_row):
        row_qa = arr_qa[i]
        if _is_mixed_qa(row_qa, qa_clear, qa_ha):
            for j in range(0, n_col):
                qa = row_qa[j]
                if math.isnan(qa):
                    continue
                if qa == qa_ha:
                    out_arr[i][j] = np.nan
    return out_arr


def mask_by_qa_df(df: pd.DataFrame, df_qa: pd.DataFrame, qa_clear=const.QA_CLEAR, qa_ha=const.QA_HA):
    arr = df.to_numpy()
    arr_qa = df_qa.to_numpy()
    arr_msked = mask_by_qa(arr, arr_qa, qa_clear, qa_ha)
    df_res = pd.DataFrame(index=df.index, columns=df.columns, data=arr_msked)
    return df_res


@nb.jit(nopython=True, cache=True)
def replace_1d(arr, tgt_vals: List, replace_val):
    n_row = len(arr)
    # array has to be float type to be assigned as NaN values
    # out_arr = np.empty((n_row,), dtype=np.float64)
    out_arr = arr.copy().astype(np.float64)
    if (replace_val is not None) and (not math.isnan(replace_val)):
        for tgt_val in tgt_vals:
            # if math.isnan(tgt_val):
            if tgt_val is None or (isinstance(tgt_val, float) and math.isnan(tgt_val)):
                for i in range(n_row):
                    val = out_arr[i]
                    if math.isnan(val):
                        out_arr[i] = replace_val
                    else:
                        out_arr[i] = val
            else:
                for i in range(n_row):
                    val = out_arr[i]
                    if val == tgt_val:
                        out_arr[i] = replace_val
                    else:
                        out_arr[i] = val

    return out_arr


@nb.jit(nopython=True, cache=True)
def replace(arr, tgt_vals: List, replace_val):
    (n_row, n_col) = arr.shape
    # array has to be float type to be assigned as NaN values
    # out_arr = np.empty((n_row, n_col), dtype=np.float64)
    out_arr = arr.copy().astype(np.float64)
    if tgt_vals is not None:
        for tgt_val in tgt_vals:
            # if tgt_val == 'None' or math.isnan(tgt_val):  # cannot compare by "==" if value is NaN
            if tgt_val is None or (isinstance(tgt_val, float) and math.isnan(tgt_val)):
                for i in range(0, n_row):
                    for j in range(0, n_col):
                        val = out_arr[i][j]
                        if math.isnan(val):
                            out_arr[i][j] = replace_val
                        else:
                            out_arr[i][j] = val
            else:
                for i in range(0, n_row):
                    for j in range(0, n_col):
                        val = out_arr[i][j]
                        if val == tgt_val:
                            out_arr[i][j] = replace_val
                        else:
                            out_arr[i][j] = val
    return out_arr


def replace_df(df: pd.DataFrame, tgt_vals: List, replace_val):
    arr = replace(df.to_numpy(), tgt_vals, replace_val)
    df_res = pd.DataFrame(index=df.index, columns=df.columns, data=arr)
    return df_res


@nb.jit(nopython=True, cache=True)
def replace_at_col_idx(arr, arr_col_idx, replace_val):
    (n_row, n_col) = arr.shape
    # array has to be float type to be assigned as NaN values
    # out_arr = np.empty((n_row, n_col), dtype=np.float64)
    out_arr = arr.copy().astype(np.float64)

    for i in range(0, n_row):
        j = arr_col_idx[i]
        out_arr[i][j] = replace_val

    return out_arr
