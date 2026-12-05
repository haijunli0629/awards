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
from awards.common.const import (
    COL_CAND,
    COL_IDX_COL,
    COL_IDX_ROW,
    COL_TGT,
    COL_TILE_CTR_LAT,
    COL_TILE_CTR_LON,
    COL_YEAR,
)
from awards.common.gdal_func import ImgBasicInfo, readDs2Arr1D
from awards.util import ard_util, file_util, rf_util
from awards.util.rf_util import (
    STR_DEM,
    STR_FEATURES,
    STR_INPUT,
    STR_LANDSAT,
    STR_MET,
    STR_MODIS,
    STR_SR,
    STR_TRAIN,
    STR_VI,
)

logger = logging.getLogger(__name__)
gdal.UseExceptions()


class RfMultiDirImgSpace:

    """ RfImgSpace is used when all metrics are stored in the same indir """

    def __init__(self, tile, indir_dict: dict, conf, target_file=None, candi_file=None):
        self.tile = tile
        self.indir_dict = indir_dict
        self.conf = conf
        self.sr_cnt = None
        self.vi_cnt = None
        self.dem_cnt = None

        self.feats = None
        self.train_feats = None

        self.info = ImgBasicInfo(file=None)
        self.tif_paths = []

        self.df_all = None
        self.is_basic_read = False

        self.target_file = target_file
        self.candi_file = candi_file

        self.check_features()
        self.read_basic_info()

    def __repr__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, s2_cnt=%s, s2_vi_cnt=%s, " \
               "t_cnt=%s)" % (self.indir_dict, self.conf, self.target_file, self.candi_file,
                              self.sr_cnt, self.vi_cnt, self.dem_cnt)

    def __str__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, s2_cnt=%s, s2_vi_cnt=%s, " \
               "t_cnt=%s)" % (self.indir_dict, self.conf, self.target_file, self.candi_file,
                              self.sr_cnt, self.vi_cnt, self.dem_cnt)

    def check_features(self):
        logger.debug("check_features")
        if not file_util.exists(self.conf):
            raise ValueError(f"conf does not exist: {self.conf}")
        sr_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_SR, STR_FEATURES)
        vi_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_VI, STR_FEATURES)
        dem_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_DEM, STR_FEATURES)
        self.sr_cnt = len(sr_feats)
        self.vi_cnt = len(vi_feats)
        self.dem_cnt = len(dem_feats)
        all_feats = sr_feats + vi_feats + dem_feats

        train_feats = rf_util.get_conf_train_feats(self.conf)

        # remove blank lines, duplicates in list
        uniq_feats = list(set(filter(None, all_feats)))
        uniq_train_feats = list(set(filter(None, train_feats)))
        cnt_feat = len(all_feats)
        cnt_feat_uniq = len(uniq_feats)
        if cnt_feat != cnt_feat_uniq:
            raise ValueError(f"cnt_feat ({cnt_feat}) != cnt_feat_uniq ({cnt_feat_uniq}, there are duplicated metrics")
        cnt_train_feat = len(train_feats)
        cnt_train_feat_uniq = len(uniq_train_feats)
        if cnt_train_feat != cnt_train_feat_uniq:
            raise ValueError(f"cnt_train_feat ({cnt_train_feat}) != cnt_train_feat_uniq ({cnt_train_feat_uniq}, "
                             f"there are duplicated train feats")

        # users should ensure that the orders of metrics and training metrics in the config file are the same
        # metrics = sorted(metrics)
        # train_features = sorted(train_features)

        self.feats = all_feats
        self.train_feats = train_feats

        len_feats = len(all_feats)
        len_train_feats = len(train_feats)
        if len_feats != len_train_feats:
            unknown = list(set(all_feats).difference(set(train_feats)))
            missing = list(set(train_feats).difference(set(all_feats)))
            logger.error("metrics are't matched with training, unknown: %s, missing: %s" % (unknown, missing))
            raise ValueError("len_feats (%s) != len_train_feats (%s), please check the metrics list "
                             "in config file: %s" % (len_feats, len_train_feats, self.conf))

        feats_dict = {
            STR_SR: all_feats[0: self.sr_cnt],
            STR_VI: all_feats[self.sr_cnt: self.sr_cnt + self.vi_cnt],
            STR_DEM: all_feats[self.sr_cnt + self.vi_cnt: len_feats]
        }
        train_feats_dict = {
            STR_SR: train_feats[0: self.sr_cnt],
            STR_VI: train_feats[self.sr_cnt: self.sr_cnt + self.vi_cnt],
            STR_DEM: train_feats[self.sr_cnt + self.vi_cnt: len_train_feats]
        }

        count = 0
        for key, cur_feats in feats_dict.items():
            cur_train_feats = train_feats_dict[key]
            cur_len = len(cur_feats)
            cur_len_train = len(cur_train_feats)
            cur_indir = self.indir_dict[key]
            if cur_len_train != cur_len:
                raise ValueError(f"key: {key}, cur_len ({cur_len}) != cur_len_train ({cur_len_train})")
            i = 0
            for feat in cur_feats:
                count += 1
                train_feat = cur_train_feats[i]
                if feat != train_feat:
                    raise ValueError(f"feat does not match with train, {count}/{len_feats}, feat: {feat}, "
                                     f"train_feat: {train_feat}, please check the metrics list in conf: {self.conf}")

                files = file_util.list_files_of(cur_indir, prefix="", suffix=f"{feat}.tif", recursive=False)
                if len(files) != 1:
                    raise ValueError("tile: %s, current feat (%s) file should be only 1, but %s found in cur_indir"
                                     " (%s)" % (self.tile, feat, len(files), cur_indir))

                tif_filepath = files[0]
                self.tif_paths.append(tif_filepath)
                i += 1

        if len(self.tif_paths) == 0:
            raise ValueError(f"no tif files found in indir_dict: {self.indir_dict}")

        if self.target_file is not None:
            if not file_util.exists(self.target_file):
                raise ValueError("target_file not exists: %s" % self.target_file)
        if self.candi_file is not None:
            if not file_util.exists(self.candi_file):
                raise ValueError("candi_file not exists: %s" % self.candi_file)

    def read_basic_info(self):
        if self.is_basic_read:
            return
        logger.debug("read_basic_info")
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

        # read the first file to determine the length
        ds = gdal.Open(self.tif_paths[0])
        arr_1d = readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
        ds = None
        cnt_read = len(arr_1d)

        for tif_path in self.tif_paths:
            logger.debug("reading file %s/%s: %s" % (i + 1, count, tif_path))
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            ds = None
            cur_cnt_read = len(arr_1d)
            if cur_cnt_read != cnt_read:
                raise ValueError(f"cur_cnt_read ({cur_cnt_read}) != cnt_read ({cnt_read}), infile: {tif_path}")
            data_dict[self.feats[i]] = arr_1d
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

        if self.candi_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.candi_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            candi_len = len(arr_1d)
            feat_len = len(df)
            if candi_len != feat_len:
                raise ValueError("candidate image size (%s) != feature image size (%s)" % (candi_len, feat_len))
            df.insert(0, COL_CAND, arr_1d)

        if is_all_read:
            self.df_all = df

        return df


# for Transformer model input
class TfMultiDirImgSpace(RfMultiDirImgSpace):

    """ TfImgSpace is used when all metrics are stored in the same indir """

    def __init__(self, tile, indir_dict: dict, conf, target_file=None, candi_file=None, year=None, tile_ctr_lon=None,
                 tile_ctr_lat=None):
        super().__init__(tile, indir_dict, conf, target_file, candi_file)
        self.year = year
        self.tile_ctr_lon = tile_ctr_lon
        self.tile_ctr_lat = tile_ctr_lat

    def read_as_df(self, xoff=0, yoff=0, xsize=None, ysize=None):
        df = super().read_as_df(xoff, yoff, xsize, ysize)
        df[COL_YEAR] = self.year
        df[COL_TILE_CTR_LON] = self.tile_ctr_lon
        df[COL_TILE_CTR_LAT] = self.tile_ctr_lat

        # Resolve effective window dimensions when reading full image / remainder
        eff_ysize = (self.info.height - yoff) if ysize is None else ysize
        eff_xsize = (self.info.width - xoff) if xsize is None else xsize

        # Get 2D row and column indices for each pixel in the full image
        rows, cols = np.indices((eff_ysize, eff_xsize))
        rows += yoff
        cols += xoff
        df[COL_IDX_ROW] = rows.flatten()
        df[COL_IDX_COL] = cols.flatten()
        return df


class RfMetMultiDirImgSpace:

    """ RfImgSpace is used when all metrics are stored in the same indir """

    def __init__(self, tile, indir_dict: dict, conf, target_file=None, candi_file=None, with_dem=True, with_exact_met=False):
        self.tile = tile
        self.indir_dict = indir_dict
        self.conf = conf
        self.met_cnt = None
        self.dem_cnt = None

        self.with_dem = with_dem
        self.with_exact_met = with_exact_met

        self.feats = None
        self.train_feats = None

        self.info = ImgBasicInfo(file=None)
        self.tif_paths = []

        self.df_all = None
        self.is_basic_read = False

        self.target_file = target_file
        self.candi_file = candi_file

        self.check_features()
        self.read_basic_info()

    def __repr__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.met_cnt)

    def __str__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.met_cnt)

    def check_features(self):
        if not file_util.exists(self.conf):
            raise ValueError(f"conf does not exist: {self.conf}")
        met_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_MET, STR_FEATURES)
        self.met_cnt = len(met_feats)
        if self.with_dem:
            dem_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_DEM, STR_FEATURES)
            self.dem_cnt = len(dem_feats)
            all_feats = met_feats + dem_feats
        else:
            all_feats = met_feats

        train_feats = rf_util.get_conf_train_feats(self.conf)

        # remove blank lines, duplicates in list
        uniq_features = list(set(filter(None, all_feats)))
        uniq_train_features = list(set(filter(None, train_feats)))
        cnt_met = len(all_feats)
        cnt_met_uniq = len(uniq_features)
        if cnt_met != cnt_met_uniq:
            raise ValueError(f"cnt_met ({cnt_met}) != cnt_met_uniq ({cnt_met_uniq}, there are duplicated metrics")
        cnt_train_met = len(train_feats)
        cnt_train_met_uniq = len(uniq_train_features)
        if cnt_train_met != cnt_train_met_uniq:
            raise ValueError(f"cnt_train_met ({cnt_train_met}) != cnt_train_met_uniq ({cnt_train_met_uniq}, "
                             f"there are duplicated train metrics")

        # users should ensure that the orders of metrics and training metrics in the config file are the same
        # metrics = sorted(metrics)
        # train_features = sorted(train_features)

        self.feats = all_feats
        self.train_feats = train_feats

        len_feats = len(all_feats)
        len_train_feats = len(train_feats)
        if len_feats != len_train_feats:
            unknown = list(set(all_feats).difference(set(train_feats)))
            missing = list(set(train_feats).difference(set(all_feats)))
            logger.error("metrics are't matched with training, unknown: %s, missing: %s" % (unknown, missing))
            raise ValueError("len_feats (%s) != len_train_feats (%s), please check the metrics list "
                             "in config file: %s" % (len_feats, len_train_feats, self.conf))

        if self.with_dem:
            feats_dict = {
                STR_MET: all_feats[0: self.met_cnt],
                STR_DEM: all_feats[self.met_cnt: len_feats]
            }
            train_feat_dict = {
                STR_MET: train_feats[0: self.met_cnt],
                STR_DEM: train_feats[self.met_cnt: len_train_feats]
            }
        else:
            feats_dict = {
                STR_MET: all_feats[0: self.met_cnt],
            }
            train_feat_dict = {
                STR_MET: train_feats[0: self.met_cnt],
            }

        count = 0
        for key, cur_feats in feats_dict.items():
            cur_train_feats = train_feat_dict[key]
            cur_len = len(cur_feats)
            cur_len_train = len(cur_train_feats)
            cur_indir = self.indir_dict[key]
            if cur_len_train != cur_len:
                raise ValueError(f"key: {key}, cur_len_features ({cur_len}) != cur_len_train_features ({cur_len_train})")
            i = 0
            for feat in cur_feats:
                count += 1
                train_feat = cur_train_feats[i]
                if feat != train_feat:
                    raise ValueError(f"feature does not match with train, {count}/{len_feats}, feat: {feat}, "
                                     f"train_feat: {train_feat}, please check the feat list in conf: {self.conf}")
                if key == STR_MET and self.with_exact_met:
                    # metrics name as exact filename
                    tif_filepath = f"{cur_indir}/{feat}.tif"
                else:
                    files = file_util.list_files_of(cur_indir, prefix="", suffix=f"{feat}.tif", recursive=False)
                    if len(files) != 1:
                        raise ValueError("tile: %s, current feat (%s) file should be only 1, but %s found in cur_indir"
                                         " (%s)" % (self.tile, feat, len(files), cur_indir))

                    tif_filepath = files[0]
                self.tif_paths.append(tif_filepath)
                i += 1

        if len(self.tif_paths) == 0:
            raise ValueError(f"no tif files found in indir_dict: {self.indir_dict}")

        if self.target_file is not None:
            if not file_util.exists(self.target_file):
                raise ValueError("target_file not exists: %s" % self.target_file)
        if self.candi_file is not None:
            if not file_util.exists(self.candi_file):
                raise ValueError("candi_file not exists: %s" % self.candi_file)

    def read_basic_info(self):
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
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            ds = None
            # arr_1d = arr_1d.astype(self.info.dtype) # features may have different dtypes, e.g., aspect/slope UInt16
            data_dict[self.feats[i]] = arr_1d
            logger.debug("reading file %s/%s: %s, len_arr_1d: %s" % (i + 1, count, tif_path, len(arr_1d)))
            i += 1

        df = pd.DataFrame(data=data_dict)
        del data_dict

        if self.target_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.target_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            tgt_len = len(arr_1d)
            feat_len = len(df)
            if tgt_len != feat_len:
                raise ValueError("target image size (%s) not equal to feature image size (%s)" % (tgt_len, feat_len))
            # df.insert(0, rf.core.basic.TGT_COL, arr_1d.astype(np.uint8))
            df.insert(0,COL_TGT, arr_1d)

        if self.candi_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.candi_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            candi_len = len(arr_1d)
            feat_len = len(df)
            if candi_len != feat_len:
                raise ValueError("candidate image size (%s) != feature image size (%s)" % (candi_len, feat_len))
            df.insert(0, COL_CAND, arr_1d)

        if is_all_read:
            self.df_all = df

        return df


class RfMetBufMultiDirImgSpace:

    """ this is specifically designed to read GLAD ARD 2-pixel buffer image"""

    def __init__(self, tile, indir_dict: dict, conf, target_file=None, candi_file=None, with_dem=True, with_exact_met=False):
        self.tile = tile
        self.indir_dict = indir_dict
        self.conf = conf
        self.met_cnt = None
        self.dem_cnt = None

        self.with_dem = with_dem
        self.with_exact_met = with_exact_met

        self.feats = None
        self.train_feats = None

        self.tif_paths_met_dict = {}
        self.tif_paths_dem_dict = {}

        self.info = ImgBasicInfo(file=None)
        self.tif_paths = []

        self.df_all = None
        self.is_basic_read = False

        self.target_file = target_file
        self.candi_file = candi_file

        self.check_features()
        self.read_basic_info()

    def __repr__(self):
        return "RfMetBufMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.met_cnt)

    def __str__(self):
        return "RfMetBufMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.met_cnt)

    def check_features(self):
        if not file_util.exists(self.conf):
            raise ValueError(f"conf does not exist: {self.conf}")
        self.met_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_MET, STR_FEATURES)
        self.met_cnt = len(self.met_feats)
        if self.with_dem:
            self.dem_feats = rf_util.get_conf_feats_list_by_section_key(self.conf, STR_DEM, STR_FEATURES)
            self.dem_cnt = len(self.dem_feats)
            all_feats = self.met_feats + self.dem_feats
        else:
            all_feats = self.met_feats

        train_feats = rf_util.get_conf_train_feats(self.conf)

        # remove blank lines, duplicates in list
        uniq_features = list(set(filter(None, all_feats)))
        uniq_train_features = list(set(filter(None, train_feats)))
        cnt_met = len(all_feats)
        cnt_met_uniq = len(uniq_features)
        if cnt_met != cnt_met_uniq:
            raise ValueError(f"cnt_met ({cnt_met}) != cnt_met_uniq ({cnt_met_uniq}, there are duplicated metrics")
        cnt_train_met = len(train_feats)
        cnt_train_met_uniq = len(uniq_train_features)
        if cnt_train_met != cnt_train_met_uniq:
            raise ValueError(f"cnt_train_met ({cnt_train_met}) != cnt_train_met_uniq ({cnt_train_met_uniq}, "
                             f"there are duplicated train metrics")

        # users should ensure that the orders of metrics and training metrics in the config file are the same
        # metrics = sorted(metrics)
        # train_features = sorted(train_features)

        self.feats = all_feats
        self.train_feats = train_feats

        len_feats = len(all_feats)
        len_train_feats = len(train_feats)
        if len_feats != len_train_feats:
            unknown = list(set(all_feats).difference(set(train_feats)))
            missing = list(set(train_feats).difference(set(all_feats)))
            logger.error("metrics are't matched with training, unknown: %s, missing: %s" % (unknown, missing))
            raise ValueError("len_feats (%s) != len_train_feats (%s), please check the metrics list "
                             "in config file: %s" % (len_feats, len_train_feats, self.conf))

        if self.with_dem:
            feats_dict = {
                STR_MET: all_feats[0: self.met_cnt],
                STR_DEM: all_feats[self.met_cnt: len_feats]
            }
            train_feat_dict = {
                STR_MET: train_feats[0: self.met_cnt],
                STR_DEM: train_feats[self.met_cnt: len_train_feats]
            }
        else:
            feats_dict = {
                STR_MET: all_feats[0: self.met_cnt],
            }
            train_feat_dict = {
                STR_MET: train_feats[0: self.met_cnt],
            }

        count = 0
        for key, cur_feats in feats_dict.items():
            cur_train_feats = train_feat_dict[key]
            cur_len = len(cur_feats)
            cur_len_train = len(cur_train_feats)
            cur_indir = self.indir_dict[key]
            if cur_len_train != cur_len:
                raise ValueError(f"key: {key}, cur_len_features ({cur_len}) != cur_len_train_features ({cur_len_train})")
            i = 0
            for feat in cur_feats:
                count += 1
                train_feat = cur_train_feats[i]
                if feat != train_feat:
                    raise ValueError(f"feature does not match with train, {count}/{len_feats}, feat: {feat}, "
                                     f"train_feat: {train_feat}, please check the feat list in conf: {self.conf}")
                if key == STR_MET and self.with_exact_met:
                    # metrics name as exact filename
                    tif_filepath = f"{cur_indir}/{feat}.tif"
                else:
                    files = file_util.list_files_of(cur_indir, prefix="", suffix=f"{feat}.tif", recursive=False)
                    if len(files) != 1:
                        raise ValueError("tile: %s, current feat (%s) file should be only 1, but %s found in cur_indir"
                                         " (%s)" % (self.tile, feat, len(files), cur_indir))

                    tif_filepath = files[0]
                self.tif_paths.append(tif_filepath)

                if key == STR_MET:
                    self.tif_paths_met_dict[feat] = tif_filepath
                if key == STR_DEM:
                    self.tif_paths_dem_dict[feat] = tif_filepath

                i += 1

        if len(self.tif_paths) == 0:
            raise ValueError(f"no tif files found in indir_dict: {self.indir_dict}")

        if self.target_file is not None:
            if not file_util.exists(self.target_file):
                raise ValueError("target_file not exists: %s" % self.target_file)
        if self.candi_file is not None:
            if not file_util.exists(self.candi_file):
                raise ValueError("candi_file not exists: %s" % self.candi_file)

    def read_basic_info(self):
        if self.is_basic_read:
            return
        info = ImgBasicInfo(self.tif_paths[0])
        # MET rasters have a 2-pixel buffer cropped in read_as_df(); adjust info to match cropped output grid
        if info.width >= ard_util.TILE_SIDE + 2 * ard_util.TILE_BUFFER and \
                info.height >= ard_util.TILE_SIDE + 2 * ard_util.TILE_BUFFER and info.geos is not None:
            buf = ard_util.TILE_BUFFER
            g = info.geos
            info.geos = (
                g[0] + buf * g[1] + buf * g[2],
                g[1],
                g[2],
                g[3] + buf * g[4] + buf * g[5],
                g[4],
                g[5],
            )
            info.width = ard_util.TILE_SIDE
            info.height = ard_util.TILE_SIDE
            info.size = info.width * info.height
        self.info = info
        self.is_basic_read = True

    def read_as_df(self):
        self.read_basic_info()
        if self.df_all is not None:
            return self.df_all

        i = 0
        count = len(self.tif_paths_met_dict)
        logger.info("%s tif_paths to read for met ..." % count)
        data_dict = dict()
        for feat, tif_path in self.tif_paths_met_dict.items():
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1, xoff=ard_util.TILE_BUFFER, yoff=ard_util.TILE_BUFFER,
                                  xsize=ard_util.TILE_SIDE, ysize=ard_util.TILE_SIDE)
            ds = None
            # arr_1d = arr_1d.astype(self.info.dtype) # features may have different dtypes, e.g., aspect/slope UInt16
            data_dict[feat] = arr_1d
            logger.debug("reading file %s/%s: %s, len_arr_1d: %s" % (i + 1, count, tif_path, len(arr_1d)))
            i += 1

        i = 0
        count = len(self.tif_paths_dem_dict)
        logger.info("%s tif_paths to read for dem ..." % count)
        for feat, tif_path in self.tif_paths_dem_dict.items():
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1)
            ds = None
            # arr_1d = arr_1d.astype(self.info.dtype) # features may have different dtypes, e.g., aspect/slope UInt16
            data_dict[feat] = arr_1d
            logger.debug("reading file %s/%s: %s, len_arr_1d: %s" % (i + 1, count, tif_path, len(arr_1d)))
            i += 1

        df = pd.DataFrame(data=data_dict)
        del data_dict

        if self.target_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.target_file, 1)
            tgt_len = len(arr_1d)
            feat_len = len(df)
            if tgt_len != feat_len:
                raise ValueError("target image size (%s) not equal to feature image size (%s)" % (tgt_len, feat_len))
            df.insert(0, COL_TGT, arr_1d)

        if self.candi_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.candi_file, 1,)
            candi_len = len(arr_1d)
            feat_len = len(df)
            if candi_len != feat_len:
                raise ValueError("candidate image size (%s) != feature image size (%s)" % (candi_len, feat_len))
            df.insert(0, COL_CAND, arr_1d)

        self.df_all = df

        return df


class RfMetMultiSatDirImgSpace:

    """ RfImgSpace is used when all metrics are stored in the same indir, multiple satellites, e.g., landsat & modis """

    def __init__(self, tile, indir_dict: dict, conf, target_file=None, candi_file=None, with_dem=True, with_exact_met=False):
        self.tile = tile
        self.indir_dict = indir_dict
        self.conf = conf
        self.input_landsat_cnt = None
        self.input_modis_cnt = None
        self.dem_cnt = None

        self.with_dem = with_dem
        self.with_exact_met = with_exact_met

        self.feats = None
        self.train_feats = None

        self.info = ImgBasicInfo(file=None)
        self.tif_paths = []

        self.df_all = None
        self.is_basic_read = False

        self.target_file = target_file
        self.candi_file = candi_file

        self.check_features()
        self.read_basic_info()

    def __repr__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.input_landsat_cnt)

    def __str__(self):
        return "RfMultiDirImgSpace(indir_dict=%s, conf=%s, target_file=%s, candi_file=%s, met_cnt=%s)" \
            % (self.indir_dict, self.conf, self.target_file, self.candi_file, self.input_landsat_cnt)

    def check_features(self):
        if not file_util.exists(self.conf):
            raise ValueError(f"conf does not exist: {self.conf}")
        # all features, add prefix to features
        input_landsat_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_INPUT, STR_LANDSAT)
        input_modis_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_INPUT, STR_MODIS)

        self.input_landsat_cnt = len(input_landsat_feats)
        self.input_modis_cnt = len(input_modis_feats)

        if self.with_dem:
            input_dem_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_INPUT, STR_DEM)
            self.dem_cnt = len(input_dem_feats)
            input_feats = input_landsat_feats + input_modis_feats + input_dem_feats
            input_feats_dict = {
                STR_LANDSAT: input_landsat_feats,
                STR_MODIS: input_modis_feats,
                STR_DEM: input_dem_feats
            }
        else:
            input_feats = input_landsat_feats + input_modis_feats
            input_feats_dict = {
                STR_LANDSAT: input_landsat_feats,
                STR_MODIS: input_modis_feats,
            }

        # training features, add prefix to features
        train_landsat_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_TRAIN, STR_LANDSAT)
        train_modis_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_TRAIN, STR_MODIS)

        if self.with_dem:
            train_dem_feats = rf_util.get_conf_feats_with_prefix(self.conf, STR_TRAIN, STR_DEM)
            train_feats = train_landsat_feats + train_modis_feats + train_dem_feats
            train_feats_dict = {
                STR_LANDSAT: train_landsat_feats,
                STR_MODIS: train_modis_feats,
                STR_DEM: train_dem_feats
            }
        else:
            train_feats = train_landsat_feats + train_modis_feats
            train_feats_dict = {
                STR_LANDSAT: train_landsat_feats,
                STR_MODIS: train_modis_feats,
            }

        # remove blank lines, duplicates in list
        uniq_features = list(set(filter(None, input_feats)))
        uniq_train_features = list(set(filter(None, train_feats)))
        cnt_input = len(input_feats)
        cnt_input_uniq = len(uniq_features)
        if cnt_input != cnt_input_uniq:
            raise ValueError(f"cnt_input ({cnt_input}) != cnt_input_uniq ({cnt_input_uniq}, there are duplicated metrics")
        cnt_train = len(train_feats)
        cnt_train_uniq = len(uniq_train_features)
        if cnt_train != cnt_train_uniq:
            raise ValueError(f"cnt_train ({cnt_train}) != cnt_train_uniq ({cnt_train_uniq}, "
                             f"there are duplicated train metrics")

        # users should ensure that the orders of metrics and training metrics in the config file are the same
        # metrics = sorted(metrics)
        # train_features = sorted(train_features)

        self.feats = input_feats
        self.train_feats = train_feats

        len_feats = len(input_feats)
        len_train_feats = len(train_feats)
        if len_feats != len_train_feats:
            unknown = list(set(input_feats).difference(set(train_feats)))
            missing = list(set(train_feats).difference(set(input_feats)))
            logger.error("metrics are't matched with training, unknown: %s, missing: %s" % (unknown, missing))
            raise ValueError("len_feats (%s) != len_train_feats (%s), please check the metrics list "
                             "in config file: %s" % (len_feats, len_train_feats, self.conf))

        count = 0
        for key, cur_feats in input_feats_dict.items():
            cur_train_feats = train_feats_dict[key]  # key as feat groups, e.g., landsat, modis, dem
            cur_len = len(cur_feats)  # feats with prefix of group, e.g., landsat, modis, dem
            cur_len_train = len(cur_train_feats)
            cur_indir = self.indir_dict[key]  # key as feat groups, e.g., landsat, modis, dem
            if cur_len_train != cur_len:
                raise ValueError(f"key: {key}, cur_len_features ({cur_len}) != cur_len_train_features ({cur_len_train})")
            i = 0
            for feat in cur_feats:
                count += 1
                train_feat = cur_train_feats[i]
                if feat != train_feat:
                    raise ValueError(f"feature does not match with train, {count}/{len_feats}, feat: {feat}, "
                                     f"train_feat: {train_feat}, please check the feat list in conf: {self.conf}")
                feat_without_prefix = '.'.join(feat.split('.')[1:])  # e.g., landsat.SWSW_minloss
                if key in (STR_LANDSAT, STR_MODIS) and self.with_exact_met:
                    # metrics name as exact filename
                    tif_filepath = f"{cur_indir}/{feat_without_prefix}.tif"
                else:
                    files = file_util.list_files_of(cur_indir, prefix="", suffix=f"{feat_without_prefix}.tif", recursive=False)
                    if len(files) != 1:
                        raise ValueError("tile: %s, current feat (%s) file should be only 1, but %s found in cur_indir"
                                         " (%s)" % (self.tile, feat, len(files), cur_indir))

                    tif_filepath = files[0]
                self.tif_paths.append(tif_filepath)
                i += 1

        if len(self.tif_paths) == 0:
            raise ValueError(f"no tif files found in indir_dict: {self.indir_dict}")

        if self.target_file is not None:
            if not file_util.exists(self.target_file):
                raise ValueError("target_file not exists: %s" % self.target_file)
        if self.candi_file is not None:
            if not file_util.exists(self.candi_file):
                raise ValueError("candi_file not exists: %s" % self.candi_file)

    def read_basic_info(self):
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
            ds = gdal.Open(tif_path)
            arr_1d = readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            ds = None
            # arr_1d = arr_1d.astype(self.info.dtype) # features may have different dtypes, e.g., aspect/slope UInt16
            data_dict[self.feats[i]] = arr_1d
            logger.debug("reading file %s/%s: %s, len_arr_1d: %s" % (i + 1, count, tif_path, len(arr_1d)))
            i += 1

        df = pd.DataFrame(data=data_dict)
        del data_dict

        if self.target_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.target_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            tgt_len = len(arr_1d)
            feat_len = len(df)
            if tgt_len != feat_len:
                raise ValueError("target image size (%s) not equal to feature image size (%s)" % (tgt_len, feat_len))
            # df.insert(0, rf.core.basic.TGT_COL, arr_1d.astype(np.uint8))
            df.insert(0, COL_TGT, arr_1d)

        if self.candi_file is not None:
            arr_1d = gdal_func.readFile2Arr1d(self.candi_file, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            candi_len = len(arr_1d)
            feat_len = len(df)
            if candi_len != feat_len:
                raise ValueError("candidate image size (%s) != feature image size (%s)" % (candi_len, feat_len))
            df.insert(0, COL_CAND, arr_1d)

        if is_all_read:
            self.df_all = df

        return df

