#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import math
from enum import Enum
from functools import total_ordering
from typing import List

import numba as nb
import numpy as np
import pandas as pd

from awards.common import const
from awards.util import nb_util

logger = logging.getLogger(__name__)

"""
composite strategies:
the input dataframe is the data from all candidates files:
    - column name: filenames containing DOY
    - row: all candidate values from images on different dates for a certain pixel
"""


class CompositeFrequency(Enum):
    CF_1_Year = "CF_1_Year"
    CF_1_Month = "CF_1_Month"
    CF_2_Week = "CF_2_Week"
    CF_15_Day = "CF_15_Day"
    CF_10_Day = "CF_10_Day"
    CF_1_Day = "CF_1_Day"
    CF_1_Week = "CF_1_Week"
    CF_3_Month = "CF_3_Month"   # temporary for seasonal composites for visualization


class CompositeRule:

    def __init__(self, freq: CompositeFrequency, interval: int, cnt: int, gap_fill_interval: int):
        self.freq = freq
        self.name = self.freq.name
        self.interval = interval
        self.cnt = cnt
        self.gap_fill_interval = gap_fill_interval

    def __repr__(self):
        return "CompositeRule(frequency: %s, name: %s, interval: %s, cnt: %s)" % \
               (self.freq.name, self.name, self.interval, self.cnt)

    def __str__(self):
        return "CompositeRule(frequency: %s, name: %s, interval: %s, cnt: %s)" % \
               (self.freq.name, self.name, self.interval, self.cnt)

    @staticmethod
    def get_rule(freq: CompositeFrequency):
        return RULE_DICT[freq]


RULE_DICT = {
    CompositeFrequency.CF_1_Year: CompositeRule(CompositeFrequency.CF_1_Year, 365, 1, 1),
    CompositeFrequency.CF_1_Month: CompositeRule(CompositeFrequency.CF_1_Month, 30, 12, 1),
    # combines last two intervals:No.27 and No.26 into No.26
    CompositeFrequency.CF_2_Week: CompositeRule(CompositeFrequency.CF_2_Week, 14, 26, 2),
    # combines last two intervals:No.25 and No.24 into No.24
    CompositeFrequency.CF_15_Day: CompositeRule(CompositeFrequency.CF_15_Day, 15, 24, 2),
    # combines last two intervals: No.37 and No.36 into No.36
    CompositeFrequency.CF_10_Day: CompositeRule(CompositeFrequency.CF_10_Day, 10, 36, 3),
    CompositeFrequency.CF_1_Day: CompositeRule(CompositeFrequency.CF_1_Day, 1, 366, 1),
    # combines last two intervals: No.53 and No.52 into No.52
    CompositeFrequency.CF_1_Week: CompositeRule(CompositeFrequency.CF_1_Week, 7, 52, 4),
    CompositeFrequency.CF_3_Month: CompositeRule(CompositeFrequency.CF_3_Month, 90, 4, 1),
}

FREQUENCY_DICT = {
    "1y": CompositeFrequency.CF_1_Year,
    "1d": CompositeFrequency.CF_1_Day,
    "1m": CompositeFrequency.CF_1_Month,
    "2w": CompositeFrequency.CF_2_Week,
    "15d": CompositeFrequency.CF_15_Day,
    "10d": CompositeFrequency.CF_10_Day,
    "1w": CompositeFrequency.CF_1_Week,
    "3m": CompositeFrequency.CF_3_Month,
}


@total_ordering
class CompositeInterval:
    def __init__(self, year: int, nth: int, comp_freq: CompositeFrequency):
        self.year = year
        self.nth = nth
        self.comp_freq = comp_freq
        composite = Composite(comp_freq)
        comp_cnt = composite.rule.cnt
        if not (1 <= nth <= comp_cnt):
            raise ValueError(f"the nth ({nth}) should be in the range of [1, {comp_cnt}] in "
                             f"composite [{composite.rule}]")

    def __repr__(self):
        return f"CompositeInterval({self.year}, {self.nth}, {self.comp_freq.name})"

    def __str__(self):
        return f"CompositeInterval({self.year}, {self.nth}, {self.comp_freq.name})"

    def to_string(self, seperator="."):
        return f"{self.year}{seperator}{self.nth:02d}"

    def _is_valid_operand(self, other):
        return (hasattr(other, "year") and hasattr(other, "nth") and hasattr(other, "comp_freq"))

    def __eq__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.year, self.nth) == (other.year, other.nth)

    def __lt__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.year, self.nth) < (other.year, other.nth)

    def __le__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.year, self.nth) <= (other.year, other.nth)

    def __gt__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.year, self.nth) > (other.year, other.nth)

    def __ge__(self, other):
        if not self._is_valid_operand(other):
            return NotImplemented
        return (self.year, self.nth) >= (other.year, other.nth)


class CompositeMetaGranule:
    """
    Meta information for composite
        idx: index of SAFE tiles list during the composite time window, starting from 0
        granule: granule ID, for example: S2A_MSIL2A_20190716T165901_N0213_R069_T15TVG_20190716T212559.SAFE
        doy: day of year
    """

    def __init__(self, idx, granule: str, doy: int):
        self.idx = idx
        self.granule = granule
        self.doy = doy

    def __repr__(self):
        return "%s,%s,%s" % (self.idx, self.granule, self.doy)

    def __str__(self):
        return "%s,%s,%s" % (self.idx, self.granule, self.doy)


class DegTilingMetaUtm:
    """
    Meta information for degree tiling
        idx: index of UTM tiles list used for degree tiling
        tile: utm tile, for example: T21TWL_20191109T145729_SR_B03_10m.tif, the tile should be '21TWL'
    """

    def __init__(self, idx, utm: str):
        self.idx = idx
        self.utm = utm

    def __repr__(self):
        return "%s, %s" % (self.idx, self.utm)

    def __str__(self):
        return "%s, %s" % (self.idx, self.utm)


class Composite:
    """ base class for composite """

    def __init__(self, freq: CompositeFrequency, invalid_data: List = None):
        self.freq = freq
        self.rule = CompositeRule.get_rule(self.freq)
        self.invalid_data = invalid_data
        self.name = "Composite"

    def do_composite(self, df: pd.DataFrame, dtype):
        logger.warning("Father class of Composite should not be invoked!")
        return

    def do_vi_composite(self, df_band: pd.DataFrame, df_vi: pd.DataFrame, dtype, vi_dtype=np.float64):
        logger.warning("Father class of Composite should not be invoked!")
        return

    def __repr__(self):
        return "Composite(rule=%s, invalid_data=%s)" % (self.rule, self.invalid_data)

    def __str__(self):
        return "Composite(name=%s, rule=%s, invalid_data=%s)" % (self.name, self.rule, self.invalid_data)


class CntComposite(Composite):
    """ count observations """

    def __init__(self, freq: CompositeFrequency, invalid_data: List):
        super().__init__(freq, invalid_data)
        self.name = "CntComposite"

    def do_composite(self, df: pd.DataFrame, dtype):
        df_valid = df[~df.isin(self.invalid_data)]
        arr = np.array(df_valid.count(axis=1), dtype='int32')  # dtype will always int32 for cnt
        arr_idx = None
        return arr, arr_idx


class SumComposite(Composite):
    """ sum up observations """

    def __init__(self, freq: CompositeFrequency, invalid_data: List):
        super().__init__(freq, invalid_data)
        self.name = "CntComposite"

    def do_composite(self, df: pd.DataFrame, dtype):
        df_valid = df[~df.isin(self.invalid_data)]
        arr = np.array(df_valid.sum(axis=1), dtype='int32')  # dtype will always int32 for cnt
        arr_idx = None
        return arr, arr_idx


class NthMaxComposite(Composite):
    """ composite by the nth maximum
        1 means the maximum
        2 means the second maximum ...
    """

    def __init__(self, freq: CompositeFrequency, invalid_data: List, nth: int, fill_val=0):
        super().__init__(freq, invalid_data)
        self.name = "NthMaxComposite(nth=%s)" % nth
        self.nth = nth
        self.fill_val = fill_val
        if self.nth <= 0:
            raise ValueError("nth (%s) must be an integer greater than 0" % nth)

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_composite(arr, invalid_data, dtype):
        arr = nb_util.replace(arr, invalid_data, np.nan)
        arr_median = nb_util.nan_median(arr, axis=1)

        # we do not calculate the median directly, due to the median value might not be in the array for even columns
        # due to the sorted files, the value on an earlier date will be used as the median value
        (n_row, n_col) = arr.shape
        arr_med_val = np.full((n_row,), np.nan)
        arr_med_col_idx = np.full((n_row,), np.nan)
        for i in range(n_row):
            row = arr[i]
            med = arr_median[i]
            min_abs = np.inf
            col_idx = 0
            for j in range(n_col):
                cur_band_val = row[j]
                if math.isnan(cur_band_val):
                    continue
                cur_abs = abs(cur_band_val - med)
                if cur_abs < min_abs:
                    min_abs = cur_abs
                    col_idx = j

            # metadata: the idx of SAFE tiles during time window as the column
            arr_med_val[i] = row[col_idx]  # find the median value for the composite
            arr_med_col_idx[i] = col_idx  # find the column idx of median value

        arr_med_val = arr_med_val.astype(dtype)
        arr_idx = arr_med_col_idx.astype(np.int16)
        return arr_med_val, arr_idx

    def do_composite(self, df: pd.DataFrame, dtype):
        col_cnt = df.shape[1]
        if self.nth > df.shape[1]:
            raise ValueError("invalid nth (%s), only %s column in df" % (self.nth, col_cnt))
        df_valid = df.replace(self.invalid_data, -np.inf)
        arr_sort = -np.sort(-df_valid.values)  # sorted columns on the row-basis, descending
        arr_argsort = df_valid.values.argsort(1)  # column index sorted

        tgt_idx = self.nth - 1
        val_col_name = "max_%d_th" % self.nth
        col_col_name = "max_%d_th_col" % self.nth

        df_stat = pd.DataFrame()
        df_stat[val_col_name] = arr_sort[:, tgt_idx]
        df_stat[col_col_name] = df_valid.columns[arr_argsort[:, tgt_idx]]
        df_stat.replace(-np.inf, self.fill_val, inplace=True)

        arr_comp = df_stat[val_col_name].to_numpy().astype(dtype)
        arr_idx = df_stat[col_col_name]
        return arr_comp, arr_idx


class NthMinComposite(Composite):
    """ composite by the nth minimum
        1 means the minimum
        2 means the second minimum ...
    """

    def __init__(self, freq: CompositeFrequency, invalid_data: List, nth: int, fill_val=0):
        super().__init__(freq, invalid_data)
        self.name = "NthMinComposite(nth=%s)" % nth
        self.nth = nth
        self.fill_val = fill_val
        if self.nth <= 0:
            raise ValueError("nth (%s) must be an integer greater than 0" % nth)

    def do_composite(self, df: pd.DataFrame, dtype):
        col_cnt = df.shape[1]
        if self.nth > df.shape[1]:
            raise ValueError("invalid nth (%s), only %s column in df" % (self.nth, col_cnt))
        df_valid = df.replace(self.invalid_data, np.PINF)
        arr_sort = np.sort(df_valid.values)  # sorted columns on the row-basis, ascending
        arr_argsort = df_valid.values.argsort(1)  # column index sorted

        tgt_idx = self.nth - 1
        val_col_name = "min_%d_th" % self.nth
        col_col_name = "min_%d_th_col" % self.nth

        df_stat = pd.DataFrame()
        df_stat[val_col_name] = arr_sort[:, tgt_idx]
        df_stat[col_col_name] = df_valid.columns[arr_argsort[:, tgt_idx]]
        df_stat.replace(np.PINF, self.fill_val, inplace=True)

        arr_comp = df_stat[val_col_name].to_numpy().astype(dtype)
        arr_idx = df_stat[col_col_name]
        return arr_comp, arr_idx


class MedianComposite(Composite):
    """ count median value in time-series
        this is band-wise, i.e. calculate median values for each band separately
    """

    def __init__(self, freq: CompositeFrequency, invalid_data: List):
        super().__init__(freq, invalid_data)
        self.name = "MedianComposite"

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_composite(arr, invalid_data, dtype):
        arr = nb_util.replace(arr, invalid_data, np.nan)
        arr_median = nb_util.nan_median(arr, axis=1)

        # we do not calculate the median directly, due to the median value might not be in the array for even columns
        # due to the sorted files, the value on an earlier date will be used as the median value
        (n_row, n_col) = arr.shape
        arr_med_val = np.full((n_row,), np.nan)
        arr_med_col_idx = np.full((n_row,), np.nan)
        for i in range(n_row):
            row = arr[i]
            med = arr_median[i]
            min_abs = np.inf
            col_idx = 0
            for j in range(n_col):
                cur_band_val = row[j]
                if math.isnan(cur_band_val):
                    continue
                cur_abs = abs(cur_band_val - med)
                if cur_abs < min_abs:
                    min_abs = cur_abs
                    col_idx = j

            # metadata: the idx of SAFE tiles during time window as the column
            arr_med_val[i] = row[col_idx]  # find the median value for the composite
            arr_med_col_idx[i] = col_idx  # find the column idx of median value

        arr_med_val = arr_med_val.astype(dtype)
        arr_idx = arr_med_col_idx.astype(np.int16)
        return arr_med_val, arr_idx

    def do_composite(self, df: pd.DataFrame, dtype):
        return self._nb_composite(df.to_numpy(), self.invalid_data, dtype)

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_composite(arr, invalid_data, dtype):
        arr = nb_util.replace(arr, invalid_data, np.nan)
        arr_median = nb_util.nan_median(arr, axis=1)

        # we do not calculate the median directly, due to the median value might not be in the array for even columns
        # due to the sorted files, the value on an earlier date will be used as the median value
        (n_row, n_col) = arr.shape
        arr_med_val = np.full((n_row,), np.nan)
        arr_med_col_idx = np.full((n_row,), np.nan)
        for i in range(n_row):
            row = arr[i]
            med = arr_median[i]
            min_abs = np.inf
            col_idx = 0
            for j in range(n_col):
                cur_band_val = row[j]
                if math.isnan(cur_band_val):
                    continue
                cur_abs = abs(cur_band_val - med)
                if cur_abs < min_abs:
                    min_abs = cur_abs
                    col_idx = j

            # metadata: the idx of SAFE tiles during time window as the column
            arr_med_val[i] = row[col_idx]  # find the median value for the composite
            arr_med_col_idx[i] = col_idx  # find the column idx of median value

        arr_med_val = arr_med_val.astype(dtype)
        arr_idx = arr_med_col_idx.astype(np.int16)
        return arr_med_val, arr_idx


class MeanComposite(Composite):
    """ composite by the mean value """

    def __init__(self, freq: CompositeFrequency, invalid_data: List):
        super().__init__(freq, invalid_data)
        self.name = "MeanComposite"

    def do_composite(self, df: pd.DataFrame, dtype):
        df = df.replace(self.invalid_data, np.nan)
        arr_mean = df.mean(axis=1)
        return arr_mean, None


class MetaComposite(Composite):
    """ do composite based on the meta idx,
        it acturally retrieves band values by per-pixel idx of SAFE tiles during the time window
    """

    def __init__(self, freq: CompositeFrequency, invalid_data: List):
        super().__init__(freq, invalid_data)
        self.name = "MetaComposite"

    def do_composite_via_meta_idx(self, df_band: pd.DataFrame, arr_meta_idx,
                                  meta_idx_nodata=const.Int16_NoData,
                                  dtype=np.int16,
                                  nodata=const.Int16_NoData):
        """
        retrieve values of a band according to the meta idx of SAFE tiles in the time window
        """
        # the meta idx is an image that records per-pixel idx of SAFE tiles in the compositing time window
        # starting from 0; by using the meta idx, we can retrieve the corresponding bands/angles/doy etc.
        # @see CompositeMetaSafe
        df_idx = pd.DataFrame()
        df_idx['idx'] = arr_meta_idx

        # set idx as 0 for cells of nodata, temporally
        df_idx_nodata = df_idx[df_idx['idx'] == meta_idx_nodata]
        df_idx[df_idx['idx'] == meta_idx_nodata] = 0

        arr_meta_idx = df_idx['idx'].values

        arr_comp = df_band.to_numpy()[np.arange(len(df_band)), arr_meta_idx]
        arr_comp = np.array(arr_comp, dtype)

        df_res = pd.DataFrame()
        df_res['comp'] = arr_comp
        df_res.loc[df_idx_nodata.index, 'comp'] = nodata  # reset cells of nodata idx as nodata of SR/NBAR
        res_arr_comp = df_res['comp'].values.astype(dtype)

        logger.debug("do_composite_via_meta_idx done...")

        return res_arr_comp


def mask_by_qa(df: pd.DataFrame, df_qa: pd.DataFrame, great_clear_val=const.QA_CLEAR,
               high_aerosol_val=const.QA_HA):
    """
    mask all valid observations before compositing, for each pixel during a specific compositing interval,
        1. if both great clear and high aerosol pixels exist, we only use the great clear pixels (to avoid potential
            artifacts from the high aerosol pixels)
        2. if only high aerosol pixels exit, all these high aerosol pixels would be used (potential artifacts from
            the high aerosol pixels may persist in the composites)
        So, after masking, the pixel QA values would be either 1 (clear) or 2 (high aesorol), or nodata
    @param df: dataframe of input band values
    @param df_qa: dataframe of corresponding qa values
    @param great_clear_val: QA code for the great clear pixels
    @param high_aerosol_val: QA code for high aerosol pixels
    @return:
    """
    # get pixels where both great clear and high aerosol pixels exist, i.e., the "mixed condition"
    df_mix = df_qa[((df_qa == great_clear_val).any(axis=1)) & ((df_qa == high_aerosol_val).any(axis=1))]
    msk = (df_qa == great_clear_val)  # build a mask by the great clear value, for each cell in the dataframe
    # mask out the high aerosol observations for pixel in the "mixed condition", if only high aerosol observations
    # exist for a pixel, all these observations would NOT be masked out, i.e., they will be used for compositing
    idx_mix = df_mix.index
    msk.columns = df.columns  # important! the columns must match in order to use mask in the where condition
    # for a pixel have both clear and high aerosol pixels (indicated by QA values), the band value with a QA of high
    #   aerosol would be masked out as NaN
    df.loc[idx_mix] = df.loc[idx_mix].where(msk.loc[idx_mix], np.nan)
    return df
