#!/usr/bin/env python
# coding: utf-8

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import ForestClassifier

logger = logging.getLogger(__name__)


def _pred_prob_with_trees_parallel(X_test, forest, jobs_limit=100):
    def _prob_by_tree(_tree: ForestClassifier, _X):
        return _tree.predict_proba(_X)

    # Parallel loop, returns values as a list
    n_jobs = forest.n_jobs
    if n_jobs is None:
        n_jobs = 1
    elif n_jobs == -1 and forest.n_estimators > jobs_limit:
        n_jobs = jobs_limit
    elif n_jobs != -1 and n_jobs > jobs_limit:
        n_jobs = jobs_limit
    logger.debug("_pred_prob_with_trees_parallel, n_jobs: %s" % n_jobs)
    res = Parallel(n_jobs=n_jobs, verbose=forest.verbose, prefer='threads')(
        delayed(_prob_by_tree)(tree, X_test)
        for tree in forest)
    return np.array(res)


def pred_prob_with_se(forest: RandomForestClassifier, X_test, with_se=True, parallel=True, jobs_limit=100,
                      tgt_class_code=1):
    logger.debug("pred with all trees starting, with_se: %s, parallel: %s, jobs_limit: %s" %
                 (with_se, parallel, jobs_limit))
    # TMP_CODE, the calibrated RF was fitted without feature names (only array)
    X_test_with_feat_names = X_test
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values

    n_jobs = forest.n_jobs  # n_jobs in initial model

    if with_se:
        if isinstance(forest, CalibratedClassifierCV):  # if is a calibrated classifier
            logger.debug("forest is an instance of CalibratedClassifierCV")
            calibrated_forest = forest
            # Collect per-tree probabilities across all calibrated CV folds
            all_fold_probs = []
            for cal_clf in calibrated_forest.calibrated_classifiers_:
                est = cal_clf.estimator
                orig_n_jobs = est.n_jobs
                if n_jobs is not None:
                    est.n_jobs = n_jobs
                try:
                    est_tgt_idx = list(est.classes_).index(tgt_class_code)
                    if parallel:
                        fold_prob = _pred_prob_with_trees_parallel(X_test, est, jobs_limit).T
                    else:
                        fold_prob = np.array([tree.predict_proba(X_test) for tree in est]).T
                    all_fold_probs.append(fold_prob[est_tgt_idx])
                finally:
                    est.n_jobs = orig_n_jobs
            prob_tgt = np.concatenate(all_fold_probs, axis=1)
            # population standard error across all trees from all folds
            res_prob_se = np.std(prob_tgt, axis=1)

            # for calibrated classifier, The predicted class is the class that has the highest probability,
            #   and can thus be different from the prediction of the uncalibrated classifier
            #   here, we use the calibrated classifier to predict probs to get the final prob; but for SE, we use all
            #   trees to make prediction then calculate the variance
            cal_tgt_idx = list(calibrated_forest.classes_).index(tgt_class_code)
            res_prob = calibrated_forest.predict_proba(X_test_with_feat_names)[:, cal_tgt_idx]
        else:
            tgt_class_idx = list(forest.classes_).index(tgt_class_code)
            if parallel:
                prob = _pred_prob_with_trees_parallel(X_test, forest, jobs_limit).T
            else:
                prob = np.array([tree.predict_proba(X_test) for tree in forest]).T
            # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier.predict_proba
            # find the index of positive target in classes_ list, for binary classification, the target output code is 1
            # prob layer contains probability for all classes, 3-d array ($class_cnt, $records_cnt, $trees_cnt)
            prob_tgt = prob[tgt_class_idx]
            # population standard error
            res_prob_se = np.std(prob_tgt, axis=1)

            # the final predictions in forest
            res_prob = np.mean(prob_tgt, axis=1)
    else:
        if isinstance(forest, CalibratedClassifierCV):  # if is a calibrated classifier
            logger.debug("forest is an instance of CalibratedClassifierCV")
            calibrated_forest = forest
            tgt_class_idx = list(forest.classes_).index(tgt_class_code)
            res_prob = calibrated_forest.predict_proba(X_test_with_feat_names)[:, tgt_class_idx]
        else:
            tgt_class_idx = list(forest.classes_).index(tgt_class_code)
            prob = forest.predict_proba(X_test)
            res_prob = prob[:, tgt_class_idx]
        res_prob_se = np.zeros(len(res_prob))
    logger.debug("pred with all trees finished")
    return res_prob, res_prob_se
