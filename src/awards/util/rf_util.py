#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

# python 3.x ConfigParser -> configparser
import configparser
import itertools
import logging

import numpy as np
import pandas as pd
import sklearn

from awards.common import const

logger = logging.getLogger(__name__)

STR_INPUT = "input"
STR_LANDSAT = "landsat"
STR_MODIS = "modis"

STR_MET = "met"
STR_SR = "sr"
STR_VI = "vi"
STR_DEM = "dem"
STR_TRAIN = "train"
STR_FEATURES = "features"

def add_prefix(input_list, prefix):
    output_list = []
    for input in input_list:
        output_list.append(f"{prefix}{input}")
    return output_list


def get_conf_feats_list_by_section_key(config_file, section, key):
    parser = configparser.RawConfigParser()
    parser.read(config_file)
    features = parser.get(section, key).strip().split('\n')
    res = []
    for feat in features:
        if feat is None or feat == "":
            continue
        else:
            res.append(feat)
    return res


def get_conf_train_feats(conf):
    feat_cols = get_conf_feats_list_by_section_key(conf, "train", "features")
    # remove blank lines in list
    feat_cols = list(filter(None, feat_cols))
    # feat_cols = np.sort(feat_cols)
    if feat_cols is None or len(feat_cols) == 0:
        raise ValueError("feat_cols is None or empty!")
    logger.info("%s feature_columns used for training: %s" % (len(feat_cols), feat_cols))
    return feat_cols


def get_conf_feats_with_prefix(conf, section=STR_TRAIN, keys=None):
    if keys is None:
        keys = [STR_TRAIN, STR_LANDSAT, STR_DEM]
    feat_cols = []
    if type(keys) is not list:
        keys = [keys]
    for key in keys:
        # training features, add prefix to features
        feats = get_conf_feats_list_by_section_key(conf, section, key)
        feats = add_prefix(feats, f"{key}.")
        feat_cols.append(feats)

    feat_cols = list(itertools.chain.from_iterable(feat_cols))
    # remove blank lines in list
    feat_cols = list(filter(None, feat_cols))
    # feat_cols = np.sort(feat_cols)
    if feat_cols is None or len(feat_cols) == 0:
        raise ValueError("feat_cols is None or empty!")
    logger.info("%s feature_columns used for training: %s" % (len(feat_cols), feat_cols))
    return feat_cols


def get_conf_feat_groups(conf):
    feat_groups = get_conf_feats_list_by_section_key(conf, "feat_groups", "features")
    # remove blank lines in list
    feat_groups = list(filter(None, feat_groups))
    feat_groups = np.sort(feat_groups)
    if feat_groups is None or len(feat_groups) == 0:
        raise ValueError("feat_group is None or empty!")
    logger.info("%s feat_groups used: %s" % (len(feat_groups), feat_groups))
    return feat_groups


def replace_nodata_with_val(df: pd.DataFrame, nodata_list, new_val=np.nan):
    for val in nodata_list:
        df.replace(val, new_val, inplace=True)
    return df


def validate_df_fillnan_with_nodata(df: pd.DataFrame, feat_cols, fill_nan_value=const.Zero, tgt_col=rf.core.basic.COL_TGT,
                                    candi_col=rf.core.basic.COL_CAND, nodata_list=None):
    if nodata_list is None:
        nodata_list = []
    logger.debug("df all shape: %s" % str(df.shape))
    cnt = len(df)

    logger.debug("validate_df_fillnan_with_nodata, fill NaN with nodata (%s)..." % fill_nan_value)
    df_features = df[feat_cols]

    # replace nodata with Nan
    # df_features = replace_nodata_with_val(df_features, nodata_list)
    # # replace nan with nan-fill-val
    # df_features = df_features.fillna(fill_nan_value)  # fill NaN with nodata value

    # 2026/02/02, replace no-data as zero
    df_features = replace_nodata_with_val(df_features, nodata_list, new_val=fill_nan_value)

    df_out = df_features
    # reconstruct df with filled features
    if tgt_col in df.columns:  # if df contain target column
        df_tgt = df[tgt_col]
        df_out = pd.concat([df_tgt, df_out], axis=1)
    if candi_col in df.columns:  # if df contain candidate column
        df_candi = df[candi_col]
        df_out = pd.concat([df_candi, df_out], axis=1)

    cnt_nodata = cnt - len(df)

    # mask out rows containing NODATA
    logger.debug("validate_df_fillnan_with_nodata, mask out rows containing NaN...")
    # mask out rows where the target containing NaN, the NaN in features have been filled with NoData value
    df = df.dropna(how='any')
    cnt_reserved = len(df)
    cnt_nan = cnt - cnt_nodata - cnt_reserved
    logger.debug("validate_df_fillnan_with_nodata, cnt: %s, cnt_nodata: %s, cnt_nan: %s, cnt_reserved: %s" %
                 (cnt, cnt_nodata, cnt_nan, cnt_reserved))
    return df_out


def validate_df(df: pd.DataFrame, feat_cols, nodata=const.Zero):
    logger.debug("df all shape: %s" % str(df.shape))
    cnt = len(df)
    df_tgt = df[rf.core.basic.COL_TGT]
    df_features = df[feat_cols]
    # mask out rows containing NODATA
    logger.debug("validate_df, mask out rows containing NaN...")
    df_features = df_features[np.all(df_features != nodata, axis=1)]
    df_tgt = df_tgt.loc[df_features.index.values]

    df = pd.concat([df_tgt, df_features], axis=1)
    cnt_nodata = cnt - len(df)

    # mask out rows containing NaN
    df = df.dropna(how='any')  # all image pixels should not be Null
    cnt_reserved = len(df)
    cnt_nan = cnt - cnt_nodata - cnt_reserved
    logger.debug("validate_df, cnt: %s, cnt_nodata: %s, cnt_nan: %s, cnt_reserved: %s" %
                 (cnt, cnt_nodata, cnt_nan, cnt_reserved))
    return df


def restore_pred(ini_rows, y_pred, y_pred_ini_idx, nodata=const.Zero, dtype=np.int64):
    # write tiff with initial prediction values
    # build index column for predicted array data
    valid_rows = len(y_pred)
    arr_pred_seq_idx = np.arange(start=0, stop=valid_rows, step=1, dtype=np.int64)
    if nodata is None:
        restored_pred = np.full((ini_rows,), const.Zero, dtype=dtype)
    else:
        y_pred[np.isnan(y_pred)] = nodata
        restored_pred = np.full((ini_rows,), nodata, dtype=dtype)

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=RuntimeWarning)
        try:
            restored_pred[y_pred_ini_idx] = y_pred[arr_pred_seq_idx]  # assign prediction
        except RuntimeWarning:
            print("Caught RuntimeWarning: invalid value encountered in cast")
    return restored_pred


def gen_metrics_matrix(tile, y_true, y_pred):
    pred_metrics = sklearn.metrics.classification_report(y_true=y_true, y_pred=y_pred, output_dict=True)
    df_pred_metrics = pd.DataFrame(pred_metrics).transpose()
    df_pred_metrics.insert(0, 'tile', tile)
    df_pred_metrics.insert(0, 'item', df_pred_metrics.index)
    df_pred_metrics['item'] = df_pred_metrics.index

    # confusion matrix, initial pred
    df_confusion = pd.crosstab(y_true, y_pred).T
    df_confusion.insert(0, 'tile', tile)
    df_confusion.insert(0, 'item', df_confusion.index)
    return df_pred_metrics, df_confusion


def sort_feats_in_group(df_feat, feat_groups):
    """ 1. simple ranking for each feature group (band/VI/dem) in descending order
        2. the column names are not changed, but they refer to ranked features from the larges to the smallest
    """
    df_list = []
    for group in feat_groups:
        df_g = df_feat.filter(regex=group, axis=1)
        if len(df_g.columns) == 0:
            raise ValueError(f"no columns found with the group ({group}) by regex in df_feat")
        arr = df_g.values
        arr.sort(axis=1)  # no ascending argument
        arr = arr[:, ::-1]  # so reverse, descending
        df_g_sorted = pd.DataFrame(arr, df_g.index, df_g.columns)
        df_list.append(df_g_sorted)
    df_sort = pd.concat(df_list, axis=1)
    return df_sort


def stats_feats_in_group(df_feat, feat_groups):
    """ 1. stats metrics for each feature group (band/VI/dem)
        2. max, min, mean, median, std
    """
    df_list = []
    for group in feat_groups:
        df_g = df_feat.filter(regex=group, axis=1)
        df_g_stat = pd.DataFrame()
        if len(df_g.columns) == 0:
            raise ValueError(f"no columns found with the group ({group}) by regex in df_feat")
        df_g_stat[f'max.{group}'] = df_g.max(axis=1)
        df_g_stat[f'min.{group}'] = df_g.min(axis=1)
        df_g_stat[f'mean.{group}'] = df_g.mean(axis=1)
        df_g_stat[f'median.{group}'] = df_g.median(axis=1)
        df_g_stat[f'std.{group}'] = df_g.std(axis=1)
        df_list.append(df_g_stat)
    df_stats = pd.concat(df_list, axis=1).astype(np.int16)
    return df_stats


def log_feat_args(with_only_rank, with_only_stat, with_add_stat, with_only_rank_stat,
                  feat_cols):
    # only use simple ranking in each feature groups (bands/VIs)
    if with_only_rank:
        logger.warning(f"with_only_rank is used, final feat cols: {len(feat_cols)}, cols: {feat_cols}")

    # only use stats in each feature groups (bands/VIs)
    if with_only_stat:
        logger.warning(f"with_only_stat is used, final feat cols: {len(feat_cols)}, cols: {feat_cols}")

    # use additional stats in each feature groups (bands/VIs) and original feature list
    if with_add_stat:
        logger.warning(f"with_add_stat is used, final feat cols: {len(feat_cols)}, cols: {feat_cols}")

    if with_only_rank_stat:
        logger.warning(f"with_only_rank_stat is used, final feat cols: {len(feat_cols)}, cols: {feat_cols}")


def determine_feats(df_feat_ini, feat_groups, with_only_rank, with_only_stat, with_add_stat, with_only_rank_stat):
    df_feat = df_feat_ini
    feat_cols = df_feat.columns.values
    feat_args = [with_only_rank, with_only_stat, with_add_stat, with_only_rank_stat]
    if feat_args.count(True) > 1:
        raise ValueError(f"only one or none of the args should be provided: {feat_args}")

    # only use simple ranking in each feature groups (bands/VIs)
    if with_only_rank:
        df_feat = sort_feats_in_group(df_feat_ini, feat_groups)
        feat_cols = df_feat.columns.values

    # only use stats in each feature groups (bands/VIs)
    if with_only_stat:
        df_feat = stats_feats_in_group(df_feat_ini, feat_groups)
        feat_cols = df_feat.columns.values

    # use additional stats in each feature groups (bands/VIs) and original feature list
    if with_add_stat:
        df_feat_stat = stats_feats_in_group(df_feat_ini, feat_groups)
        df_feat = pd.concat([df_feat_ini, df_feat_stat], axis=1)  # concat original features and stats
        feat_cols = df_feat.columns.values

    # use rank and stats in each feature groups (bands/VIs)
    if with_only_rank_stat:
        df_feat_rank = sort_feats_in_group(df_feat_ini, feat_groups)
        df_feat_stat = stats_feats_in_group(df_feat_ini, feat_groups)
        df_feat = pd.concat([df_feat_rank, df_feat_stat], axis=1)  # concat original features and stats
        feat_cols = df_feat.columns.values

    return feat_cols, df_feat
