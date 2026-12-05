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

from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score

from awards.common import const

logger = logging.getLogger(__name__)

SPLIT_PERCENTAGE = 0.3
RANDOM_STATE = const.RANDOM_STATE
CV = 5
NO_CV = [(slice(None), slice(None))]
N_ITERATION = 50

# fore regression sampling
BINS = [0, 0.2, 0.5, 1.0]
LABELS = ['low', 'medium', 'high']
BINS_10 = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LABELS_10 = [f"frac_{x}" for x in BINS_10[1:]]
N_1DEG_PIX = 4000 * 4000
N_LEAST_NEG = int(N_1DEG_PIX * 0.01)  # 160,000 negative

# for us/can mapping, corn
RANDOM_GRID = {
    'n_estimators': randint(100, 300),
    'max_depth': randint(10, 50),
    'max_features': randint(20, 170),
    'min_samples_split': randint(10, 50),
    'min_samples_leaf': randint(5, 50),
}

CV_SCORING = {'accuracy': make_scorer(accuracy_score),
              'precision': make_scorer(precision_score),
              'recall': make_scorer(recall_score),
              'f1_score': make_scorer(f1_score)}


# other basic optimal params
# max_depth = 20
# max_features = 'auto'
# min_samples_leaf = 20
# min_samples_split = 20
# n_estimators = 150


def oob_score_func(estimator, X, y):
    return estimator.oob_score_


# oob_score_func already matches scikit-learn's scorer signature (estimator, X, y) -> float
oob_scorer = oob_score_func


def get_basic_rf_classifier_default_weight(max_depth, max_features,
                                           min_samples_leaf, min_samples_split, n_estimators, n_jobs=-1):
    rfc = RandomForestClassifier(max_depth=max_depth,
                                 max_features=max_features,
                                 min_samples_leaf=min_samples_leaf,
                                 min_samples_split=min_samples_split,
                                 n_estimators=n_estimators,
                                 oob_score=True, random_state=RANDOM_STATE, n_jobs=n_jobs, verbose=False)
    return rfc


def get_basic_rf_classifier(max_depth, max_features,
                            min_samples_leaf, min_samples_split, n_estimators, n_jobs=-1):
    rfc = RandomForestClassifier(max_depth=max_depth,
                                 max_features=max_features,
                                 min_samples_leaf=min_samples_leaf,
                                 min_samples_split=min_samples_split,
                                 n_estimators=n_estimators,
                                 oob_score=True, random_state=RANDOM_STATE, n_jobs=n_jobs, verbose=False,
                                 class_weight="balanced")
    return rfc


def get_basic_rf_regressor(max_depth, max_features,
                           min_samples_leaf, min_samples_split, n_estimators, n_jobs=-1):
    rfc = RandomForestRegressor(max_depth=max_depth,
                                max_features=max_features,
                                min_samples_leaf=min_samples_leaf,
                                min_samples_split=min_samples_split,
                                n_estimators=n_estimators,
                                oob_score=True, random_state=RANDOM_STATE, n_jobs=n_jobs, verbose=False)
    return rfc


class RFModelParam:

    def __init__(self, max_depth, max_features, min_samples_leaf, min_samples_split, n_estimators, n_jobs):
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs

    def __repr__(self):
        return "RFModelParam(max_depth: %s, max_features: %s, min_samples_leaf: %s, " \
               "min_samples_split: %s, n_estimators: %s, n_jobs: %s)" % \
            (self.max_depth, self.max_features, self.min_samples_leaf, self.min_samples_split, self.n_estimators,
             self.n_jobs)

    def __str__(self):
        return "RFModelParam(max_depth: %s, max_features: %s, min_samples_leaf: %s, " \
               "min_samples_split: %s, n_estimators: %s, n_jobs: %s)" % \
            (self.max_depth, self.max_features, self.min_samples_leaf, self.min_samples_split, self.n_estimators,
             self.n_jobs)


def build_model_param_from_args(args):
    # model params
    max_depth = args.max_depth
    # max_features = func.str2int(args.max_features)
    max_features = args.max_features
    min_samples_leaf = args.min_samples_leaf
    min_samples_split = args.min_samples_split
    n_estimators = args.n_estimators
    n_jobs = args.n_jobs

    if max_depth == "None" or max_depth is None:
        max_depth = None
    else:
        max_depth = int(max_depth)

    if max_features == "None" or max_features is None:
        max_features = None
    elif max_features in ["sqrt", "log2"]:
        pass
    elif isinstance(max_features, str) and "." in max_features:
        max_features = float(max_features)
    elif isinstance(max_features, float):
        pass
    else:
        max_features = int(max_features)

    model_param = RFModelParam(max_depth, max_features, min_samples_leaf, min_samples_split, n_estimators, n_jobs)
    logger.debug("modelParam: %s" % model_param)
    return model_param


def parse_args(desc="parse basic parameters for RF"):
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument("-max_depth",
                        "--max_depth",
                        required=True,
                        help="max_depth")
    parser.add_argument("-max_features",
                        "--max_features",
                        required=True,
                        help="max_features")
    parser.add_argument("-min_samples_leaf",
                        "--min_samples_leaf",
                        required=True,
                        type=int,
                        help="min_samples_leaf")
    parser.add_argument("-min_samples_split",
                        "--min_samples_split",
                        required=True,
                        type=int,
                        help="min_samples_split")
    parser.add_argument("-n_estimators",
                        "--n_estimators",
                        required=True,
                        type=int,
                        help="n_estimators")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    max_depth = args.max_depth
    max_features = args.max_features
    min_samples_leaf = args.min_samples_leaf
    min_samples_split = args.min_samples_split
    n_estimators = args.n_estimators

    logger.debug("max_depth: %s, max_features: %s, min_samples_leaf: %s, min_samples_split: %s, n_estimators: %s" % (
        max_depth, max_features, min_samples_leaf, min_samples_split, n_estimators))

    return max_depth, max_features, min_samples_leaf, min_samples_split, n_estimators


def add_xgb_args_to_group(args_group):
    # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    args_group.add_argument("-max_depth",
                            "--max_depth",
                            required=True,
                            # type=int,  # int, default=None
                            help="max_depth")
    args_group.add_argument("-max_features",
                            "--max_features",
                            # type=int,  # max_features{“sqrt”, “log2”, None}, int or float, default=”sqrt”
                            required=True,
                            help="max_features")
    args_group.add_argument("-min_samples_leaf",
                            "--min_samples_leaf",
                            required=True,
                            type=int,  # int or float, default=1
                            help="min_samples_leaf")
    args_group.add_argument("-min_samples_split",
                            "--min_samples_split",
                            required=True,
                            type=int,  # int or float, default=2
                            help="min_samples_split")
    args_group.add_argument("-n_estimators",
                            "--n_estimators",
                            required=True,
                            type=int,  # int, default=100
                            help="n_estimators")
    args_group.add_argument("-n_jobs",
                            "--n_jobs",
                            required=False,
                            default=-1,
                            type=int,  # int, default=100
                            help="n_jobs")


def add_model_args_to_group(args_group):
    # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    args_group.add_argument("-max_depth",
                            "--max_depth",
                            required=True,
                            # type=int,  # int, default=None
                            help="max_depth")
    args_group.add_argument("-max_features",
                            "--max_features",
                            # type=int,  # max_features{“sqrt”, “log2”, None}, int or float, default=”sqrt”
                            required=True,
                            help="max_features")
    args_group.add_argument("-min_samples_leaf",
                            "--min_samples_leaf",
                            required=True,
                            type=int,  # int or float, default=1
                            help="min_samples_leaf")
    args_group.add_argument("-min_samples_split",
                            "--min_samples_split",
                            required=True,
                            type=int,  # int or float, default=2
                            help="min_samples_split")
    args_group.add_argument("-n_estimators",
                            "--n_estimators",
                            required=True,
                            type=int,  # int, default=100
                            help="n_estimators")
    args_group.add_argument("-n_jobs",
                            "--n_jobs",
                            required=False,
                            default=-1,
                            type=int,  # int, default=100
                            help="n_jobs")


def add_model_args_to_group_v2(args_group):
    args_group.add_argument("-max_depth",
                            "--max_depth",
                            required=True,
                            help="max_depth")
    args_group.add_argument("-max_features",
                            "--max_features",
                            required=True,
                            help="max_features")
    args_group.add_argument("-min_samples_leaf",
                            "--min_samples_leaf",
                            required=True,
                            type=int,
                            help="min_samples_leaf")
    args_group.add_argument("-min_samples_split",
                            "--min_samples_split",
                            required=True,
                            type=int,
                            help="min_samples_split")
    args_group.add_argument("-n_estimators",
                            "--n_estimators",
                            required=True,
                            type=int,
                            help="n_estimators")
    args_group.add_argument("-n_jobs",
                            "--n_jobs",
                            required=False,
                            default=-1,
                            type=int,
                            help="n_jobs")
