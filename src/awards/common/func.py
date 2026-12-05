#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import os
import os.path
import shutil
import subprocess
from datetime import datetime
from subprocess import PIPE, STDOUT, Popen

import numpy as np
from osgeo import gdal
from scipy import stats
from skimage.metrics import mean_squared_error
from sklearn import metrics

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def cal_rrmse(y_true, y_pred):
    rmse = cal_rmse(y_true, y_pred)
    mean_val = y_true.mean()
    rrmse = rmse / mean_val
    return rrmse

def cal_mean_diff(y_true, y_pred):
    diff = y_pred.mean() - y_true.mean()
    return diff

def cal_mae(y_true, y_pred):
    return metrics.mean_absolute_error(y_true, y_pred)


def cal_rmse(y_true, y_pred):
    # This is equivalent to manually taking the square root of the MSE:
    mse = mean_squared_error(y_true, y_pred)
    rmse_manual = np.sqrt(mse)
    # return metrics.mean_squared_error(y_true, y_pred, squared=False)
    return rmse_manual


def cal_mbe(y_true, y_pred):
    '''
    Parameters:
        y_true (array): Array of observed values
        y_pred (array): Array of prediction values

    Returns:
        mbe (float): Biais score
    '''
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_true = y_true.reshape(len(y_true),1)
    y_pred = y_pred.reshape(len(y_pred),1)
    diff = (y_pred - y_true)
    mbe = diff.mean()
    return mbe


def rsquared(x, y):
    """ Return R^2 where x and y are array-like."""

    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r2 = r_value**2
    return r2.round(3)

def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]


def backup_file(filepath):
    if not (os.path.exists(filepath)):
        logger.warning("backup, initial filepath (%s) not exists, skip." % filepath)
        return

    now_str = datetime.now().strftime("%Y.%m.%d-%H.%M.%S.%f")[:-3]
    bak = "{}.bak.{}".format(filepath, now_str)
    os.rename(filepath, bak)


def mkdir(tgt_dir):
    if not os.path.exists(tgt_dir):
        os.makedirs(tgt_dir, exist_ok=True)


def rmdir(tgt_dir):
    if os.path.exists(tgt_dir):
        if os.path.isdir(tgt_dir):
            shutil.rmtree(tgt_dir)
        else:
            os.remove(tgt_dir)


def mkdir_for_file(filepath):
    tgt_dir = os.path.dirname(filepath)
    if tgt_dir and not os.path.exists(tgt_dir):
        os.makedirs(tgt_dir, exist_ok=True)


def get_filelist(root, suffix):
    filelist = []
    for path, dirs, files in os.walk(root):
        for file in files:
            if (file.endswith(suffix)):
                filelist.append(os.path.join(path, file))

    return filelist


def must_arr_len(arr, tgt_len):
    arr_len = len(arr)
    if tgt_len != arr_len:
        raise ValueError("ERROR: arr len should be %s, but actual %s, arr: %s" % (tgt_len, arr_len, arr))


def must_contain_substr(src_str, substr):
    if substr not in src_str:
        raise ValueError("ERROR: substr (%s) not exists in src_str (%s)" % (substr, src_str))


def get_filename_in_path(filepath):
    return os.path.basename(filepath)


def get_filename_without_extension(basename):
    return os.path.splitext(basename)[0]


def get_dir_in_path(filepath):
    return os.path.dirname(filepath)


def str2int(s):
    """if string is int, return in int, else return string"""
    try:
        return int(s)
    except ValueError:
        return s


def run_cmd(cmd, shell=False, with_exception=True):
    logger.debug("run cmd: %s" % ' '.join(cmd))
    with Popen(cmd, shell=shell, stdout=PIPE, stderr=STDOUT) as process:
        stdout = _run_process_with_output_realtime(process)
        lines = []
        for line in stdout:
            lines.append(line)
            logger.debug(line)
        exit_code = process.wait()
        if exit_code != 0:
            msg = "exit code is %s with cmd: [%s], stdout:\n%s" % (exit_code, ' '.join(cmd), '\n'.join(lines))
            if with_exception:
                for line in stdout:
                    logger.error(line)
                raise ValueError(msg)
            else:
                logger.error(msg)
                return False
    return True


def _run_process_with_output_realtime(process: subprocess):
    while True:
        raw = process.stdout.readline()
        if not raw:
            break
        yield raw.rstrip().decode("utf-8", errors="replace")
