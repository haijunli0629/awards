#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from awards.common.const import COL_TGT, RANDOM_STATE, Int16_NoData
from awards.ml.rf.core.basic import (
    SPLIT_PERCENTAGE,
    RFModelParam,
    add_model_args_to_group,
    build_model_param_from_args,
    get_basic_rf_classifier,
    get_basic_rf_classifier_default_weight,
)
from awards.util import args_util, data_util, file_util, rf_util

logger = logging.getLogger(__name__)


def do(in_csv, model_name, outdir, conf, random_state, model_param: RFModelParam, test_percent=SPLIT_PERCENTAGE,
       with_overwrite=False, with_default_weight=False):
    begin_time = datetime.now()
    file_util.mkdir(outdir)

    out_model = "%s/%s.model" % (outdir, model_name)
    if not with_overwrite and file_util.exists(out_model):
        logger.warning(f"out_model exist: {out_model}")
        return

    feat_cols = rf_util.get_conf_train_feats(conf)

    logger.info("reading csv file: %s" % in_csv)
    df = pd.read_csv(in_csv)

    # tmp_df = df.head()

    df = df[(df[COL_TGT].isin(['0', '1', 0, 1]))]  # select rows where target is in [0, 1]
    df = df.reset_index(drop=True)

    df = rf_util.validate_df_fillnan_with_nodata(df, feat_cols, fill_nan_value=Int16_NoData)
    # exclude all-NoData rows from training
    valid_feat_mask = ~(df[feat_cols] == Int16_NoData).all(axis=1)
    df = df[valid_feat_mask].reset_index(drop=True)
    df_feat = df[feat_cols]
    df_tgt = df[COL_TGT]

    x_data = df_feat
    y_data = df_tgt.astype(np.uint8)
    total_rows = len(y_data)

    logger.info("stat_uniq...")
    data_util.stat_uniq(y_data)

    # Splitting train data into training and validation datasets, use stratify to keep similar percentage of targets in
    # training/test datasets
    logger.info(f"split with percent: {test_percent}, random_state: {random_state}")
    x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=test_percent,
                                                        random_state=random_state, stratify=y_data)

    logger.info("y_train stat_uniq")
    data_util.stat_uniq(y_train)

    logger.info("y_test stat_uniq")
    data_util.stat_uniq(y_test)

    train_rows = len(y_train)
    test_rows = len(y_test)
    logger.info("total_rows: %s, train_rows: %s, test_rows: %s" % (total_rows, train_rows, test_rows))

    if with_default_weight:
        # get rfc by params
        rfc = get_basic_rf_classifier_default_weight(model_param.max_depth,
                                                           model_param.max_features,
                                                           model_param.min_samples_leaf,
                                                           model_param.min_samples_split,
                                                           model_param.n_estimators,
                                                           model_param.n_jobs)

    else:
        # get rfc by params
        rfc = get_basic_rf_classifier(model_param.max_depth,
                                            model_param.max_features,
                                            model_param.min_samples_leaf,
                                            model_param.min_samples_split,
                                            model_param.n_estimators,
                                            model_param.n_jobs)

    logger.info('parameters: %s' % rfc.get_params())

    # create classifier with params
    logger.info("model fit starting...")
    model = rfc.fit(x_train, y_train)

    # predictions for training
    logger.info("model predict for train starting...")
    y_pred_train = model.predict(x_train)

    # predictions for test
    logger.info("model predict for test starting...")
    y_pred_test = model.predict(x_test)

    logger.info("probability threshold analysis for test dataset:")
    from sklearn.metrics import f1_score, precision_score, recall_score
    classes = list(rfc.classes_)
    if 1 in classes:
        proba = rfc.predict_proba(x_test)[:, classes.index(1)]
    else:
        proba = np.zeros(len(x_test), dtype=float)
    for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        pred = (proba >= t).astype(int)
        p = precision_score(y_test, pred, zero_division=0)
        r = recall_score(y_test, pred, zero_division=0)
        f1 = f1_score(y_test, pred, zero_division=0)
        logger.info(f"Probability: {t:.2f}  Precision={p:.3f}  Recall={r:.3f}  F1={f1:.3f}")

    end_time = datetime.now()
    running_time = end_time - begin_time
    logger.info("done, running time: %s" % running_time)

    out_metrics = "%s/%s.metrics.csv" % (outdir, model_name)
    logger.info("metrics report to file: %s" % out_metrics)
    train_metrics = sklearn.metrics.classification_report(y_true=y_train, y_pred=y_pred_train, output_dict=True)
    test_metrics = sklearn.metrics.classification_report(y_true=y_test, y_pred=y_pred_test, output_dict=True)

    rows = len(y_data)

    df_train_metrics = pd.DataFrame(train_metrics).transpose()
    df_train_metrics.insert(0, 'model', model_name)
    df_train_metrics.insert(1, 'rows', rows)
    df_train_metrics.insert(2, 'role', "training")
    df_train_metrics.insert(2, 'running_time', running_time)

    df_test_metrics = pd.DataFrame(test_metrics).transpose()
    df_test_metrics.insert(0, 'role', "testing")

    df_metrics = pd.concat([df_train_metrics, df_test_metrics], ignore_index=False, axis=1)
    df_metrics.to_csv(out_metrics, index=True, header=True, sep=',', float_format='%.3f')

    # confusion matrix
    out_metrics_matrix_train = "%s/%s.matrix.train.csv" % (outdir, model_name)
    logger.info("training confusion matrix to file: %s" % out_metrics_matrix_train)
    df_confusion_train = pd.crosstab(y_train, y_pred_train).T
    df_confusion_train.to_csv(out_metrics_matrix_train)

    out_metrics_matrix_test = "%s/%s.matrix.test.csv" % (outdir, model_name)
    logger.info("testing confusion matrix to file: %s" % out_metrics_matrix_test)
    df_confusion_test = pd.crosstab(y_test, y_pred_test).T
    df_confusion_test.to_csv(out_metrics_matrix_test)

    # save the model to disk
    logger.info("model to file: %s" % out_model)
    joblib.dump(model, out_model)

    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 0)
    logger.info("      oob_score_: %0.3f" % rfc.oob_score_)
    logger.info("training metrics:\n %s" % df_train_metrics)
    logger.info("    test metrics:\n %s" % df_test_metrics)
    logger.info("training confusion matrix:\n %s" % df_confusion_train)
    logger.info("    test confusion matrix:\n %s" % df_confusion_test)

    # Get numerical feature importance
    importances = list(rfc.feature_importances_)
    # List of tuples with variable and importance
    # feature_importances = [(feature, round(importance, 3)) for feature, importance in zip(feat_cols, importances)]
    feature_importances = [(feature, importance) for feature, importance in zip(feat_cols, importances)]
    # Sort the feature importances by most important first
    feature_importances = sorted(feature_importances, key=lambda x: x[1], reverse=True)

    # Print out the feature and importance
    [logger.debug('Variable: {:30} Importance: {}'.format(*pair)) for pair in feature_importances]

    # List of features sorted from most to least important
    sorted_importances = [importance[1] for importance in feature_importances]
    sorted_features = [importance[0] for importance in feature_importances]
    # Cumulative importances
    cumulative_importances = np.cumsum(sorted_importances)
    feat = []
    impo = []
    for pair in feature_importances:
        feat.append(pair[0])
        impo.append(pair[1])
    df_impo = pd.DataFrame()
    df_impo['feature'] = feat
    df_impo['importance'] = impo

    out_imp_csv = "%s/%s.feature.importance.csv" % (outdir, model_name)
    logger.info("save features and importance to file: %s" % out_imp_csv)
    # df_impo.to_csv(out_imp_csv, index=False, header=True, sep=',', float_format='%.3f')
    df_impo.to_csv(out_imp_csv, index=False, header=True, sep=',', float_format='%.6f')

    # save the most important features by threshold
    # Find number of features for cumulative importance of percent
    # Add 1 because Python is zero-indexed
    per = 0.95
    above = np.where(cumulative_importances >= per)[0]
    n_imp = int(above[0]) + 1 if len(above) > 0 else len(feature_importances)
    logger.info('number of features for cumulative importance percentage of %s: %s/%s' %
                (per, n_imp, len(feature_importances)))
    sorted_features_imp = sorted_features[:n_imp]
    sorted_features_imp.sort()
    df_cols_imp = pd.DataFrame()
    df_cols_imp['cols_imp_p{0}'.format(per)] = np.array(sorted_features_imp)

    out_cols_imp_csv = "%s/%s.columns.imp.csv" % (outdir, model_name)
    logger.info("save the most important features by threshold (%s) to file: %s" % (per, out_cols_imp_csv))
    df_cols_imp.to_csv(out_cols_imp_csv, index=False, header=True, sep=',')


def main():
    parser = argparse.ArgumentParser(description="train model, save model/metrics")
    parser.add_argument("-i",
                        "--in_csv",
                        required=True,
                        help="input csv file")
    parser.add_argument("-n",
                        "--model_name",
                        required=True,
                        help="model name")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir for model and csv files")
    parser.add_argument("-c",
                        "--conf",
                        required=True,
                        help="config file which defines metrics list")
    parser.add_argument("-r",
                        "--random_state",
                        required=False,
                        type=int,
                        default=RANDOM_STATE,
                        help="config file which defines metrics list")
    parser.add_argument("--with-default-weight",
                        dest="with_default_weight",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args_util.add_arg_for_overwrite(parser)

    model_param_group = parser.add_argument_group(title="model params")
    add_model_args_to_group(model_param_group)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.info("Args: %s" % vars(args))
    
    in_csv = args.in_csv
    model_name = args.model_name
    outdir = args.outdir
    conf = args.conf
    random_state = args.random_state
    with_overwrite = args.with_overwrite
    with_default_weight = args.with_default_weight

    # model params
    model_param = build_model_param_from_args(args)
    do(in_csv, model_name, outdir, conf, random_state, model_param, with_overwrite=with_overwrite,
       with_default_weight=with_default_weight)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("train model start...")
        main()
        logger.info("train model done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
