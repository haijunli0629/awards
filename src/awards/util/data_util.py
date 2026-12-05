#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
import logging
import random
from functools import reduce

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from awards.util import file_util

logger = logging.getLogger(__name__)

CHUNK_SIZE = 100000


def gen_random(min_val=-0.05, max_val=0.05, abs_threshold=0.01):
    while True:
        val = random.uniform(min_val, max_val)
        if abs(val) > abs_threshold:
            return val


def get_arr_nmax_nmin(df: pd.DataFrame, nth=2):
    # sort to get the nth max / nth min
    arr_vals = df.to_numpy(dtype=np.float64) if hasattr(df, "to_numpy") else np.asarray(df, dtype=np.float64)
    n_rows, n_cols = arr_vals.shape
    if n_cols < nth:
        nan_vals = np.full((n_rows,), np.nan, dtype=np.float64)
        bad_idx = np.full((n_rows,), -1, dtype=np.int64)
        return nan_vals, nan_vals.copy(), bad_idx, bad_idx.copy()
    arr_smax = -np.sort(-arr_vals, axis=1)[:, nth - 1]  # nth = 2, means smax, the column index will be nth - 1 = 1
    arr_smax_idx = np.argsort(-arr_vals, axis=1)[:, nth - 1]  # smax idx
    arr_smax_idx = np.where(np.isnan(arr_smax), -1, arr_smax_idx)

    arr_smin = np.sort(arr_vals, axis=1)[:, nth - 1]  # smin
    arr_smin_idx = np.argsort(arr_vals, axis=1)[:, nth - 1]  # smin idx
    arr_smin_idx = np.where(np.isnan(arr_smin), -1, arr_smin_idx)
    return arr_smax, arr_smin, arr_smax_idx, arr_smin_idx


def valid_range(arr, replace_val, valid_min=0, valid_max=10000):
    arr = arr.astype(float)
    arr[arr < valid_min] = replace_val
    arr[arr > valid_max] = replace_val
    return arr


def concat_dfs(df_list, skip_headers=True):
    # combine all files in the list
    if skip_headers:
        values_list = []
        for df in df_list:
            values_list.append(df.values)
        df0 = df_list[0]
        combined_df = pd.DataFrame(np.concatenate(values_list), columns=df0.columns)
    else:
        combined_df = pd.concat(df_list)
    return combined_df


def merge_csv_on_column_ini(csv_list, target_column, outfile):
    ini_dfs = []
    for csv in csv_list:
        ini_dfs.append(pd.read_csv(csv))
    dfs = [df.set_index(target_column) for df in ini_dfs]
    res_df = pd.concat(dfs, axis=1).reset_index()
    res_df.to_csv(outfile, index=False, header=True, sep=',', float_format='%.3f')


def merge_csv_on_column(csv_list, target_column, outfile):
    dfs = map(pd.read_csv, csv_list)
    # merge = partial(pd.merge, on=[target_column], how='outer')
    # df = reduce(merge, dfs)
    df = reduce(lambda left,right: pd.merge(left, right, on=target_column), dfs)
    df.to_csv(outfile, index=False, header=True, sep=',', float_format='%.3f')


def merge_csv_and_write(csv_list, outfile, chunk_size=CHUNK_SIZE, cols=None, with_overwrite=False):
    n_df = len(csv_list)
    cnt = 0
    total_rows = 0
    first_one = True
    logger.info("merge with chunk (%s) starting..." % chunk_size)

    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist, out_csv: {outfile}")
        return
    if with_overwrite and file_util.exists(outfile):
        file_util.rmdir(outfile)

    file_util.mkdir_for_file(outfile)
    for a_csv in csv_list:
        logger.info(f"csv: {a_csv}")
        # if it is not the first csv file then skip the header row (row 0) of that file
        if first_one:
            skip_row = []
        else:
            skip_row = [0]
        try:
             chunk_container = pd.read_csv(a_csv, chunksize=chunk_size, header=None, skiprows=skip_row, names=cols)
        except EmptyDataError:
            logger.warning("empty data for csv (%s), skip." % (a_csv))
            continue

        file_rows = 0
        for chunk in chunk_container:
            chunk_rows = chunk.shape[0]
            file_rows += chunk_rows
            # no need to append index and header
            chunk.to_csv(outfile, mode="a", index=False, header=False, float_format='%.6f')

        cnt += 1
        total_rows += file_rows
        logger.info("%s/%s file merged: %s, rows: %s, total_rows: %s" % (cnt, n_df, a_csv, file_rows, total_rows))
        first_one = False

    logger.info("total files merged: %s, total rows: %s, outfile: %s" % (cnt, total_rows, outfile))


def merge_csv_as_df(csv_list, chunk_size=100_000, cols=None, dtype=None, usecols=None):
    """
    Merge many CSVs into a single pandas DataFrame without writing to disk.

    Parameters
    ----------
    csv_list : list[str | Path]
        CSV file paths.
    chunk_size : int
        Rows per chunk when reading.
    cols : list[str] | None
        If provided, the CSVs are treated as *headerless* and these names are used.
        If None, CSVs are assumed to have a header row (header=0).
    dtype : dict | None
        Optional dtype mapping passed to read_csv.
    usecols : list[str] | None
        Optional subset of columns to read.
    logger : logging.Logger | None
        Optional logger for progress messages.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame (empty if no data).
    """
    frames = []
    total_rows = 0

    # If cols=None we assume each CSV has its own header row (header=0).
    # If cols is given, we treat files as headerless (header=None, names=cols).
    read_header = 0 if cols is None else None
    read_names  = None if cols is None else cols

    for i, a_csv in enumerate(csv_list, 1):
        logger.info(f"[{i}/{len(csv_list)}] reading {a_csv}")
        try:
            reader = pd.read_csv(
                a_csv,
                chunksize=chunk_size,
                header=read_header,
                names=read_names,
                dtype=dtype,
                usecols=usecols,
                low_memory=False
            )
        except EmptyDataError:
            logger.warning(f"empty CSV, skipped: {a_csv}")
            continue

        file_rows = 0
        for chunk in reader:
            frames.append(chunk)
            file_rows += len(chunk)

        total_rows += file_rows
        logger.info(f"rows read from {a_csv}: {file_rows} (total so far: {total_rows})")

    if not frames:
        if cols is not None:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"merged {len(csv_list)} files, total rows: {len(df)}")
    return df


def stat_uniq(arr):
    total_rows = len(arr)
    unique, counts = np.unique(arr, return_counts=True)
    count_dict = {int(k): int(v) for k, v in zip(unique, counts)}
    logger.info(f"total_rows: {total_rows}, uniq target counts: {count_dict}")
    return unique, counts
