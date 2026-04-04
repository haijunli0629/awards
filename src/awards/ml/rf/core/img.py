#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging

import numpy as np
import pandas as pd
from osgeo import gdal

from awards.common import gdal_func
from awards.common.const import COL_TGT
from awards.common.gdal_func import ImgBasicInfo, readDs2Arr1D
from awards.util import file_util, rf_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


class RfBasicImg:

    def __init__(self, pred_file, prob_file, prob_se_file):
        self.pred_file = pred_file
        self.prob_file = prob_file
        self.prob_se_file = prob_se_file

    def __repr__(self):
        return "RfBasicImg(pred_file=%s, prob_file=%s, prob_se_file=%s)" % \
               (self.pred_file, self.prob_file, self.prob_se_file)

    def __str__(self):
        return "RfBasicImg(pred_file=%s, prob_file=%s, prob_se_file=%s)" % \
               (self.pred_file, self.prob_file, self.prob_se_file)


class RfImgSpace:

    def __init__(self, tile, indir, conf, target_file=None):
        self.tile = tile
        self.indir = indir
        self.conf = conf
        self.metrics = None
        self.s2_cnt = None
        self.s2_vi_cnt = None
        self.t_cnt = None

        self.info = ImgBasicInfo(file=None)

        self.tif_paths = []
        self.train_metrics = None

        self.df_all = None
        self.is_basic_read = False

        self.target_file = target_file

        self.check_metrics()
        self.read_basic_info()

    def __repr__(self):
        return "RfImgSpace(indir=%s, conf=%s, target_file=%s, s2_cnt=%s, s2_vi_cnt=%s, t_cnt=%s)" % \
               (self.indir, self.conf, self.target_file, self.s2_cnt,  self.s2_vi_cnt, self.t_cnt)

    def __str__(self):
        return "RfImgSpace(indir=%s, conf=%s, target_file=%s, s2_cnt=%s, s2_vi_cnt=%s, t_cnt=%s)" % \
               (self.indir, self.conf, self.target_file, self.s2_cnt,  self.s2_vi_cnt, self.t_cnt)

    def check_metrics(self):
        key = "metrics"
        s2_metrics = rf_util.get_conf_features_list_by_section_key(self.conf, "s2", key)
        s2_vi_metrics = rf_util.get_conf_features_list_by_section_key(self.conf, "s2_vi", key)
        topo_metrics = rf_util.get_conf_features_list_by_section_key(self.conf, "topography", key)

        self.s2_cnt = len(s2_metrics)
        self.s2_vi_cnt = len(s2_vi_metrics)
        self.t_cnt = len(topo_metrics)
        metrics = s2_metrics + s2_vi_metrics + topo_metrics

        train_metrics = rf_util.get_conf_features_list_by_section_key(self.conf, "train", key)

        # remove blank lines, duplicates in list
        self.metrics = list(set(filter(None, metrics)))
        self.train_metrics = list(set(filter(None, train_metrics)))

        self.metrics = np.sort(self.metrics)
        self.train_metrics = np.sort(self.train_metrics)

        len_metrics = len(self.metrics)
        len_train_metrics = len(self.train_metrics)
        if len_metrics != len_train_metrics:
            unknown = list(set(self.metrics).difference(set(self.train_metrics)))
            missing = list(set(self.train_metrics).difference(set(self.metrics)))
            logger.error("metrics are't matched with training, unknown: %s, missing: %s" % (unknown, missing))
            raise ValueError("len_metrics (%s) != len_train_metrics (%s), please check the metrics list "
                             "in config file: %s" % (len_metrics, len_train_metrics, self.conf))

        i = 0
        for metric in self.metrics:
            train_metric = self.train_metrics[i]
            if metric != train_metric:
                raise ValueError("metric does not match with train, %s/%s, metric:%s, train_metrics:%s, please check "
                                 "the metrics list in config file: %s" % (
                                     i + 1, len_metrics, metric, train_metric, self.conf))
            files = file_util.list_files_of(self.indir, prefix=self.tile, suffix="%s.tif" % metric, recursive=False)
            if len(files) != 1:
                raise ValueError("tile: %s, current metric (%s) file should be only 1, but %s found in indir (%s)"
                                 % (self.tile, metric, len(files), self.indir))

            tif_filepath = files[0]
            self.tif_paths.append(tif_filepath)
            i += 1

        if self.target_file is not None:
            if not file_util.exists(self.target_file):
                raise ValueError("target_file not exists: %s" % self.target_file)

    def read_basic_info(self):
        if len(self.tif_paths) == 0:
            logger.error("read_basic_info error, no tif files found in indir: %s" % self.indir)
            return
        if self.is_basic_read:
            return
        self.info = ImgBasicInfo(self.tif_paths[0])
        self.is_basic_read = True

    def read_as_df(self, xoff=0, yoff=0, xsize=None, ysize=None):
        self.read_basic_info()
        is_all_read = xoff == 0 and yoff == 0 and xsize is None and ysize is None
        if is_all_read:
            if self.df_all is not None:
                return self.df_all

        i = 0
        count = len(self.tif_paths)
        logger.info("%s tif_paths to read..." % count)
        data_dict = dict()
        for tif_path in self.tif_paths:
            logger.debug("reading file %s/%s: %s" % (i + 1, count, tif_path))
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            data_dict[self.metrics[i]] = arr_1d
            i += 1

        df = pd.DataFrame(data=data_dict)
        del data_dict

        if self.target_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.target_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            tgt_len = len(arr_1d)
            feat_len = len(df)
            if tgt_len != feat_len:
                raise ValueError("target image size (%s) not equal to feature image size (%s)" % (tgt_len, feat_len))
            df.insert(0, COL_TGT, arr_1d)

        if is_all_read:
            self.df_all = df

        return df
