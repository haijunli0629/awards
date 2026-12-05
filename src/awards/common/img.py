#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import logging
import math
import os
from typing import List

import numba as nb
import numpy as np
import pandas as pd
from osgeo import gdal, gdal_array
from pandas import DataFrame

from awards.common import const, gdal_func
from awards.common.const import Satellite
from awards.common.gdal_func import ImgBasicInfo
from awards.composite.core.strategy import (
    Composite,
    CompositeInterval,
    CompositeMetaGranule,
    CompositeRule,
    DegTilingMetaUtm,
)
from awards.util import comp_util, data_util, file_util, nb_util
from awards.util.rs_file_util import CompImgUtil, ImgUtil, S2ImgUtil

logger = logging.getLogger(__name__)
gdal.UseExceptions()
# https://stackoverflow.com/questions/20625582/how-to-deal-with-settingwithcopywarning-in-pandas
pd.options.mode.chained_assignment = None  # default='warn'


class CompImg:
    def __init__(self, comp_intv: CompositeInterval = None, band_file=None, idx_file=None, doy_file=None, qa_file=None,
                 granule_file=None):
        self.comp_intv = comp_intv
        self.band_file = band_file
        self.idx_file = idx_file
        self.doy_file = doy_file
        self.qa_file = qa_file
        self.granule_file = granule_file

    def __repr__(self):
        return "CompImg(comp_intv=%s, band_file=%s, idx_file=%s, doy_file=%s, qa_file=%s, granule_file=%s)" % \
            (self.comp_intv, self.band_file, self.idx_file, self.doy_file, self.qa_file, self.granule_file)

    def __str__(self):
        return "CompImg(comp_intv=%s, band_file=%s, idx_file=%s, doy_file=%s, qa_file=%s, granule_file=%s)" % \
            (self.comp_intv, self.band_file, self.idx_file, self.doy_file, self.qa_file, self.granule_file)

    def check_file_existence(self):
        if not file_util.exists(self.band_file):
            raise ValueError(f"file not exists: {self.band_file}")
        if not file_util.exists(self.idx_file):
            raise ValueError(f"file not exists: {self.idx_file}")
        if not file_util.exists(self.doy_file):
            raise ValueError(f"file not exists: {self.doy_file}")
        if self.qa_file is not None and not file_util.exists(self.qa_file):
            raise ValueError(f"file not exists: {self.qa_file}")


class ImgSpace:
    """image space for safe S2 images"""

    def __init__(self, sat: Satellite = None, file_paths: list = None, dict_file_paths: dict = None, with_sort=False,
                 info: ImgBasicInfo = None):
        # logger.debug(f"ImgSpace ini, sat: {sat}")
        if file_paths is None and dict_file_paths is None:
            raise ValueError("both file_paths and dict_file_paths is None")
        """ dict_file_paths, a dict of filename and filepath"""
        if file_paths is not None:
            if with_sort:
                self.file_paths = sorted(file_paths)
            else:
                self.file_paths = file_paths
            self.file_ids = range(len(file_paths))
        # if a dict is provide, we will use the dict filepaths and ids
        if dict_file_paths is not None:
            logger.debug("dict_file_paths would override the original file_paths and ignore with_sort ...")
            self.file_ids = [key for key, value in dict_file_paths.items()]
            self.file_paths = [value for key, value in dict_file_paths.items()]

        self.sat = sat
        self.img_util = ImgUtil(self.sat)
        self.dict_file_paths = dict_file_paths

        self.is_basic_read = False
        if info is not None:
            self.info = info
            self.is_basic_read = True
        else:
            self.read_basic_info()
            self.is_basic_read = True

        self.df_all = None
        self.meta_granules = []

        self.x_arr = None
        self.dict_arr = None

    def read_granules_list(self):
        if len(self.meta_granules) > 0:
            return self.meta_granules
        granules = set()
        idx = 0
        cnt = len(self.file_paths)
        for i in range(0, cnt):
            cur_file_path = self.file_paths[i]
            granule = self.img_util.parse_granule(cur_file_path)
            if granule in granules:
                logger.warning(f"read_granules_list, duplicated granule: {granule}")
                continue
            filename = file_util.get_filename_in_path(cur_file_path)
            doy = self.img_util.parse_doy(filename)
            meta = CompositeMetaGranule(idx=idx, granule=granule, doy=doy)
            self.meta_granules.append(meta)
            granules.add(granule)
            idx += 1
        return self.meta_granules

    def read_basic_info(self):
        if self.is_basic_read:
            return
        if len(self.file_paths) == 0:
            logger.error("read_basic_info error, no files provided")
            return
        example_file = self.file_paths[0]
        self.info = ImgBasicInfo(example_file)
        self.is_basic_read = True

    def read_as_x_arr(self, xoff=0, yoff=0, xsize=None, ysize=None, with_invalid=False, check_dtype=True,
                      as_dtype=True):
        """ return a 3d array, with corresponding file ids, which could be used as columns as a df """
        self.read_basic_info()
        is_all_read = xoff == 0 and yoff == 0 and xsize is None and ysize is None
        if is_all_read:
            if self.x_arr is not None:
                return self.x_arr, self.file_ids

        i = 0
        count = len(self.file_paths)
        logger.info("%s file_paths to read..." % count)
        arr_2d_list = []
        for path in self.file_paths:
            logger.info("reading file %s/%s: %s" % (i + 1, count, path))
            ds = gdal.Open(path)
            gdal_dtype = ds.GetRasterBand(1).DataType
            dtype = gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype)
            if check_dtype:
                if gdal_dtype != self.info.gdal_dtype:
                    raise ValueError("ERROR: gdal_dtype is inconsistent: %s, path: %s" % (gdal_dtype, path))
            try:
                arr_2d = gdal_func.readDs2Arr(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            except Exception as e:
                if with_invalid:
                    logger.warning(f"with_invalid is True, current block will be nodata, error: {e}")
                    arr_2d = np.full((ysize, xsize), self.info.nodata)
                else:
                    logger.exception(e)
                    raise e

            # 1. when we preprocess for SR without 'range_limit'/'cld_msk', we will copy the *.Harm.jp2 to tif directly,
            #    so the copied SR would be the same as *.jp2, in UInt16, nodata=const.Zero
            # 2. but the Angles files are Int16, nodata=const.Zero
            # that's why we cannot check dtype for BRDF correction, and here we cannot use the 'astype', which would
            # convert UInt16 to Int16 data in a wrong way
            if as_dtype:
                arr_2d_list.append(arr_2d.astype(dtype))
            else:
                arr_2d_list.append(arr_2d)
            i += 1

        x_arr = np.stack(arr_2d_list)
        if is_all_read:
            self.x_arr = x_arr
        return x_arr, self.file_ids

    def read_as_df(self, xoff=0, yoff=0, xsize=None, ysize=None, with_invalid=False, with_file_ids_as_columns=False,
                   check_gdal_dtype=True):
        self.read_basic_info()
        is_all_read = xoff == 0 and yoff == 0 and xsize is None and ysize is None
        if is_all_read:
            if self.df_all is not None:
                return self.df_all

        data_dict = dict()
        i = 0
        count = len(self.file_paths)
        logger.info("%s file_paths to read..." % count)
        for path in self.file_paths:
            logger.info("reading file %s/%s: %s" % (i + 1, count, path))
            ds = gdal.Open(path)
            gdal_dtype = ds.GetRasterBand(1).DataType
            if check_gdal_dtype:
                if gdal_dtype != self.info.gdal_dtype:
                    raise ValueError("ERROR: gdal_dtype is inconsistent: %s, path: %s" % (gdal_dtype, path))
            try:
                arr_1d = gdal_func.readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            except Exception as e:
                if with_invalid:
                    logger.error(f"with_invalid is True, current block will be nodata, error: {e}")
                    arr_1d = np.full((ysize, xsize), self.info.nodata).flatten()
                else:
                    logger.exception(e)
                    raise e

            # logger.debug("reading file %s/%s: %s, done" % (i + 1, count, path))

            # doy = ImgFileUtil.parse_day_of_year(path)
            # df[doy] = arr_1d
            # 2021-12-08, we use the idx of SAFE tiles during time window as the column
            # all other information could be retrieved by the idx
            # @see CompositeMetaSafe
            # df[i] = arr_1d
            # to suppress pandas warning
            # "PerformanceWarning: DataFrame is highly fragmented. This is usually the result of
            # calling `frame.insert` many times, which has poor performance."
            data_dict[i] = arr_1d
            i += 1

        if with_file_ids_as_columns:
            df = pd.DataFrame.from_dict(data=data_dict)
            df.columns = self.file_ids  # columns are file_ids
        else:
            df = pd.DataFrame(data=data_dict)  # columns are RangeIndex(0, 1, 2, …, n) by default
        del data_dict

        if is_all_read:
            self.df_all = df

        return df


class ExtImgSpace(ImgSpace):
    """ extended image space for maximum VI composite
        two image file list:
            1. initial band files
            2. extended image files, such as NDVI/NDWI etc.
    """

    def __init__(self, sat, file_paths, ext_file_paths, with_sort=False):
        super().__init__(sat, file_paths, with_sort=with_sort)
        if with_sort:
            self.ext_file_paths = sorted(ext_file_paths)
        else:
            self.ext_file_paths = ext_file_paths
        self.ext_gdal_dtype = None
        self.ext_dtype = None
        self.df_ext_all = None
        self._check_consistency()

    def _check_consistency(self):
        """ check consistency between initial bands and extended files"""
        cnt = len(self.file_paths)
        ext_cnt = len(self.ext_file_paths)
        if cnt == 0 or ext_cnt == 0:
            raise ValueError("no file (%s) or ext_file (%s) found!" % (cnt, ext_cnt))
        if cnt != ext_cnt:
            raise ValueError("the count of files (%s) and ext files (%s) are not equal!" % (cnt, ext_cnt))

        self.tile = S2ImgUtil.parse_tile(self.file_paths[0])
        for i in range(0, cnt):
            cur_file_path = self.file_paths[i]
            cur_ext_file_path = self.ext_file_paths[i]
            filename = file_util.get_filename_in_path(cur_file_path)
            ext_filename = file_util.get_filename_in_path(cur_ext_file_path)
            prefix = self.img_util.get_filename_prefix(filename)
            ext_prefix = self.img_util.get_filename_prefix(ext_filename)
            tile = self.img_util.parse_tile(cur_file_path)
            ext_tile = self.img_util.parse_tile(cur_ext_file_path)
            if self.tile != tile or tile != ext_tile:
                raise ValueError("%s/%s, the tile of file (%s) and ext file (%s) are not equal! Should be the tile: "
                                 "%s" % (i + 1, cnt, prefix, ext_prefix, self.tile))
            if prefix != ext_prefix:
                raise ValueError("%s/%s, the prefix of file (%s) and ext file (%s) are not equal!" %
                                 (i + 1, cnt, prefix, ext_prefix))

            granule_id = self.img_util.parse_granule(cur_file_path)
            doy = self.img_util.parse_doy(cur_file_path)
            meta = CompositeMetaGranule(idx=i, granule=granule_id, doy=doy)
            self.meta_granules.append(meta)

    def read_basic_info(self):
        super(ExtImgSpace, self).read_basic_info()
        if len(self.ext_file_paths) == 0:
            logger.error("read_basic_info error, no ext files provided")
            return
        ds = gdal.Open(self.ext_file_paths[0])
        self.ext_gdal_dtype = ds.GetRasterBand(1).DataType
        self.ext_dtype = gdal_array.GDALTypeCodeToNumericTypeCode(self.ext_gdal_dtype)
        ds = None

    def read_ext_as_df(self, xoff=0, yoff=0, xsize=None, ysize=None):
        self.read_basic_info()
        is_all_read = xoff == 0 and yoff == 0 and xsize is None and ysize is None
        if is_all_read:
            if self.df_ext_all is not None:
                return self.df_ext_all

        # df = pd.DataFrame()
        data_dict = dict()
        i = 0
        count = len(self.ext_file_paths)
        logger.info("%s ext_file_paths to read..." % count)
        for path in self.ext_file_paths:
            logger.debug("reading ext file %s/%s: %s" % (i + 1, count, path))
            ds = gdal.Open(path)
            gdal_dtype = ds.GetRasterBand(1).DataType
            if gdal_dtype != self.ext_gdal_dtype:
                raise ValueError("ERROR: gdal_dtype is inconsistent: %s, path: %s" % (gdal_dtype, path))
            arr_1d = gdal_func.readDs2Arr1D(ds, 1, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
            #
            # filename = file_util.get_filename_in_path(path)
            # doy = ImgFileUtil.parse_day_of_year(path)
            # df[doy] = arr_1d
            # 2021-12-08, we use the idx of SAFE tiles during time window as the column
            # all other information could be retrieved by the idx
            # @see CompositeMetaSafe
            # to suppress pandas warning
            # "PerformanceWarning: DataFrame is highly fragmented. This is usually the result of
            # calling `frame.insert` many times, which has poor performance."
            data_dict[i] = arr_1d
            i += 1

        df = pd.DataFrame(data=data_dict)
        del data_dict

        if is_all_read:
            self.df_ext_all = df

        return df


class Jp2ImgSpace:
    """ for jp2 band files"""

    def __init__(self, jp2_dir, resolution):
        self.jp2_dir = jp2_dir
        self.resolution = resolution
        self.blue = None
        self.green = None
        self.red = None
        self.nir = None
        self.nnir = None
        self.swir1 = None
        self.swir2 = None
        self.prefix = None

        self._look_for_jp2()

    def _look_for_jp2(self):
        self.blue = file_util.list_files(self.jp2_dir, "%s_%s.jp2" % (const.S2_BLUE, self.resolution))[0]
        blue_filename = file_util.get_filename_in_path(self.blue)
        self.prefix = S2ImgUtil.get_filename_prefix(blue_filename)
        # please note: some bands might be missing due to different resolutions
        self.blue = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_BLUE, self.resolution)
        self.green = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_GREEN, self.resolution)
        self.red = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_RED, self.resolution)
        self.nir = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_NIR, self.resolution)
        self.nnir = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_NNIR, self.resolution)
        self.swir1 = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_SWIR1, self.resolution)
        self.swir2 = "{0}/{1}_{2}_{3}.jp2".format(self.jp2_dir, self.prefix, const.S2_SWIR2, self.resolution)


class BandImgSpace:
    """ for S2 multiple bands image """

    def __init__(self, blue=None, green=None, red=None, nir=None, swir1=None, swir2=None):
        self.blue = blue
        self.green = green
        self.red = red
        self.nir = nir
        self.swir1 = swir1
        self.swir2 = swir2


class S2BandImgSpace(BandImgSpace):
    """ for S2 multiple bands image """

    def __init__(self, blue=None, green=None, red=None, nir=None, swir1=None, swir2=None,
                 re1=None, re2=None, re3=None, nnir=None):
        super().__init__(blue, green, red, nir, swir1, swir2)
        self.re1 = re1
        self.re2 = re2
        self.re3 = re3
        self.nnir = nnir


class HlsBandImgSpace(S2BandImgSpace):
    """ for HLS multiple bands image """

    def __init__(self, blue=None, green=None, red=None, nir=None, swir1=None, swir2=None,
                 re1=None, re2=None, re3=None, nnir=None, tir1=None, tir2=None):
        super().__init__(blue, green, red, nir, swir1, swir2, re1, re2, re3, nnir)
        self.tir1 = tir1
        self.tir2 = tir2


class LinearGapFillImgYearsQaSpace(ImgSpace):
    """ image space for gap filling on composite images
        1. with different composite frequency, the temporal window to select candidates for linear interpolation might
            be different
            a. for monthly composite 3 intervals could be used (1 previous image and 1 next image for current image)
            b. for 15-d composite, 5 intervals could be used (2 previous images and 2 next images for current image)
            c. for 10-d composite, 7 intervals could be used (3 previous images and 3 next images for current image)
        2. read all intervals of val/doy/idx images at once into memory,
            then select required columns in df_all for interpolation
    """

    def __init__(self, sat: Satellite, comp: Composite, comp_imgs: List[CompImg],
                 tgt_comp_intervals: List[CompositeInterval]):
        self.comp = comp
        self.tgt_comp_intvs = tgt_comp_intervals
        self.comp_imgs = comp_imgs
        self.n_val = len(comp_imgs)
        self.meta_idx_info = ImgBasicInfo(file=None)
        self.meta_doy_info = ImgBasicInfo(file=None)

        dict_file_paths = {}
        years = set()
        comp_intvs = []
        min_candi_comp_intv = comp_imgs[0].comp_intv
        max_candi_comp_intv = comp_imgs[0].comp_intv
        min_comp_img = comp_imgs[0]
        max_comp_img = comp_imgs[0]
        self.intv_str_comp_img_dict = {}
        for i in range(0, self.n_val):
            img = self.comp_imgs[i]
            cur_comp_intv = img.comp_intv
            year = cur_comp_intv.year
            nth = cur_comp_intv.nth
            dict_file_paths[f"val_img_{year:04d}_{nth:02d}"] = img.band_file
            dict_file_paths[f"doy_img_{year:04d}_{nth:02d}"] = img.doy_file
            dict_file_paths[f"idx_img_{year:04d}_{nth:02d}"] = img.idx_file
            dict_file_paths[f"qa_img_{year:04d}_{nth:02d}"] = img.qa_file
            years.add(year)
            comp_intvs.append(cur_comp_intv)
            if cur_comp_intv < min_candi_comp_intv:
                min_candi_comp_intv = cur_comp_intv
                min_comp_img = img
            if cur_comp_intv > max_candi_comp_intv:
                max_candi_comp_intv = cur_comp_intv
                max_comp_img = img
            self.intv_str_comp_img_dict[cur_comp_intv.to_string()] = img

        self.candi_comp_intvs = comp_intvs
        self.max_candi_comp_intv = max_candi_comp_intv  # valid maximum interval
        self.min_candi_comp_intv = min_candi_comp_intv  # valid minimum interval
        self.min_comp_img = min_comp_img  # valid maximum interval
        self.max_comp_img = max_comp_img  # valid minimum interval

        self.within_a_year = False
        if len(years) > 1:
            self.within_a_year = True

        super().__init__(sat=sat, dict_file_paths=dict_file_paths)
        self._check()

    def get_comp_img_by_intv(self, intv: CompositeInterval):
        return self.intv_str_comp_img_dict[intv.to_string()]

    def _check(self):
        for img in self.comp_imgs:
            img.check_file_existence()
        self.read_basic_info()

    def read_basic_info(self):
        if self.is_basic_read:
            return
        img = self.comp_imgs[0]
        self.info = ImgBasicInfo(img.band_file)
        self.meta_idx_info = ImgBasicInfo(img.idx_file)
        self.meta_doy_info = ImgBasicInfo(img.doy_file)
        self.meta_qa_info = ImgBasicInfo(img.qa_file)
        self.is_basic_read = True

    def _check_tgt_interval(self, tgt_comp_intv: CompositeInterval):
        if not (self.min_candi_comp_intv < tgt_comp_intv < self.max_candi_comp_intv):
            raise ValueError(f"tgt_interval ({tgt_comp_intv}) is not in the valid range, min_valid_interval: "
                             f"{self.min_candi_comp_intv}, max_valid_interval: {self.max_candi_comp_intv}, boundary "
                             f"interval should be excluded.")

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_get_candidates(arr, arr_doys, arr_qas, arr_years):
        """
        get candidates for filling
        @param arr: band values
        @param arr_doys: doy values
        @param arr_qas: qa values
        @param arr_years: year values
        @return:
        """
        (n_row, n_col) = arr.shape
        out_arr_band = np.empty((n_row,))
        out_arr_doy = np.empty((n_row,))
        out_arr_qa = np.empty((n_row,))
        out_arr_year = np.empty((n_row,))

        # for the timeseries obs for each pixel, if clear/ha obs exist at the same time, the ha obs. should be masked out
        #    i.e., only clear pixels would be used for gap-filling in such a case
        arr_msked = nb_util.mask_by_qa(arr, arr_qas)

        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,37
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        for i in range(0, n_row):
            row_bands = arr_msked[i]
            col_idx = 0
            # found minimum column idx with valid data (the closest pre/nxt obs for gap-filling), and break
            for j in range(0, n_col):
                val = row_bands[j]
                if not math.isnan(val):
                    col_idx = j
                    break
            out_arr_band[i] = row_bands[col_idx]
            out_arr_doy[i] = arr_doys[i][col_idx]
            out_arr_qa[i] = arr_qas[i][col_idx]
            out_arr_year[i] = arr_years[i][col_idx]
        return out_arr_band, out_arr_doy, out_arr_qa, out_arr_year

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_set_tgt_qa(arr_cur, arr_cur_qa,
                       arr_pre, arr_pre_doy, arr_pre_qa,
                       arr_nxt, arr_nxt_doy, arr_nxt_qa):
        """
        gap-filling by linear interpolation based on DOY. this could be implemented across multiple years (such as the
        market year 2022 in South America: 2021/10 - 2022.09)

        to use the high aerosol pixels as potential clear pixel to increase valid observations for a pixel in a
        compositing interval, different strategies will be used for the missing pixels (i.e., NoData pixels) and the
        high aerosol pixels

        For missing pixels
            1. Use the “real” clear pixels of the preceding and subsequent compositing interval, if they are both
                available
            2. If the “real” clear pixel does not exist, use the nearest high aerosol pixels
            3. Otherwise, no gap-filling is implemented (NoData)

        For the high aerosol pixels
            1. If the “real” clear pixels of the preceding and subsequent compositing interval are both available, use a
                gap-filled value to replace current high aerosol pixels
            2. If not, keep current high aerosol pixels (although artifacts may still persist)

        @param arr_cur:
        @param arr_cur_qa:
        @param arr_pre:
        @param arr_pre_doy:
        @param arr_pre_qa:
        @param arr_nxt:
        @param arr_nxt_doy:
        @param arr_nxt_qa:
        @return:
        """
        n_row = len(arr_cur)
        out_arr_tgt = np.empty((n_row,), dtype=np.bool_)
        out_arr_qa = np.empty((n_row,), dtype=np.uint8)
        for i in range(0, n_row):
            out_arr_tgt[i] = False
            out_arr_qa[i] = const.QA_NODATA  # initialize as no data

            cur_val = arr_cur[i]

            # current image is nan or zero
            tgt_invalid = math.isnan(cur_val)
            # nan or zero in pre/nxt obs/doy
            pre_nxt_obs_invalid = math.isnan(arr_pre[i]) or math.isnan(arr_nxt[i])
            pre_nxt_doy_invalid = math.isnan(arr_pre_doy[i]) or math.isnan(arr_nxt_doy[i])
            # must condition for fill: pre/nxt band and doy is valid
            pre_nxt_valid = not pre_nxt_obs_invalid and not pre_nxt_doy_invalid
            # clear in pre/nxt obs
            pre_nxt_clear = arr_pre_qa[i] == const.QA_CLEAR and arr_nxt_qa[i] == const.QA_CLEAR
            # high aerosol in pre/nxt obs
            pre_nxt_aerosol = arr_pre_qa[i] == const.QA_HA or arr_nxt_qa[i] == const.QA_HA

            # invalid data pixels to be filled (replaced by filled value from pre/nxt obs.)
            if tgt_invalid and pre_nxt_valid:
                out_arr_tgt[i] = True
                # 31 - sub-type 1: fill no data only with clear pixels
                if pre_nxt_clear:
                    out_arr_qa[i] = const.QA_INTP_MISS_WITH_CLEAR
                # 32 - sub-type 2: fill no data with HA pixels
                if pre_nxt_aerosol:
                    out_arr_qa[i] = const.QA_INTP_MISS_WITH_HA

            # target type 2: for high aerosol pixels, if only pre/nxt pixels are both clear, we will use gap-fill
            tgt_valid = not tgt_invalid  # Not Nan or zero
            tgt_aerosol = arr_cur_qa[i] == const.QA_HA  # but it's a high aerosol pixel
            if tgt_valid and tgt_aerosol:
                if pre_nxt_valid and pre_nxt_clear:
                    # clear in pre/nxt obs, eligible for gap-filling
                    # 33 - the HA pixel will be replaced when both pre/nxt pixels are clear pixels
                    out_arr_tgt[i] = True
                    out_arr_qa[i] = const.QA_INTP_HA_WITH_CLEAR
                else:
                    # 2 - high aerosol pixels retained (not replaced by filled value from clear pre/nxt obs.)
                    out_arr_qa[i] = const.QA_HA

            # 1 - clear pixels
            if tgt_valid and arr_cur_qa[i] == const.QA_CLEAR:
                out_arr_qa[i] = const.QA_CLEAR

        return out_arr_tgt, out_arr_qa

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_linear_iterp(arr_pre, arr_cur, arr_nxt,
                         arr_pre_doy, arr_nxt_doy, cur_doy: int,
                         arr_cur_meta_idx, arr_cur_meta_doy, arr_cur_target,
                         arr_pre_year, arr_nxt_year, tgt_year):
        """
        fill gaps
        @param arr_pre: array of previous image
        @param arr_cur: array of current image to be interpolated
        @param arr_nxt: array of next image
        @param arr_pre_doy: array of previous DOY image
        @param arr_nxt_doy: array of next DOY image
        @param cur_doy: array of current DOY image
        @param arr_cur_meta_idx: array of current meta idx image
        @param arr_cur_meta_doy: array of current meta DOY image
        @param arr_pre_year: array of previous year for each pixel
            (a tile may have pixels in different years for a compositing interval, for example, for the target weekly
            interval 2022.03, the previous image might come from 2022.51/52 or 2022.01/02)
        @param arr_nxt_year: array of next year for each pixel
        @param tgt_year: target year to be interpolated
        @return: arrays of band/idx/doy values
        """
        # linear interpolation to fill the timeseries gaps
        # Griffiths, P., et al. (2019). "Intra-annual reflectance composites from Sentinel-2 and Landsat for
        # national-scale crop and land cover mapping." Remote Sensing of Environment 220: 135-151.
        size = len(arr_cur)
        # copy output buffers so source df_all columns (especially doy_img for upgraded HA pixels) are never mutated in-place
        out_arr_cur = arr_cur.copy()
        out_arr_meta_idx = arr_cur_meta_idx.copy()
        out_arr_meta_doy = arr_cur_meta_doy.copy()
        for i in range(0, size):
            if not arr_cur_target[i]:
                continue
            # only process target pixels, we need to make sure that the set_fill_tgt_qa() method has set the target and
            # qa correctly and all the target pixels are eligible for filling, otherwise, exceptions may be thrown
            nxt = arr_nxt[i]
            pre = arr_pre[i]
            range_sr = nxt - pre
            pre_year = arr_pre_year[i]
            nxt_year = arr_nxt_year[i]
            pre_doy = arr_pre_doy[i]
            nxt_doy = arr_nxt_doy[i]
            pre_year_days = nb_util.days_of_year(pre_year)

            # get range of doy for each pixel: 1. in same years, 2. in different years
            # assuming there are only 2 different years and the pre_year is always the earlier year
            if pre_year == nxt_year:  # same year
                range_doy = nxt_doy - pre_doy
            else:  # different year
                range_doy = pre_year_days - pre_doy + nxt_doy

            if range_doy <= 0:
                continue

            # get delt_doy
            if tgt_year == pre_year:  # same year
                delt_doy = cur_doy - pre_doy
            else:  # different year
                delt_doy = pre_year_days - pre_doy + cur_doy

            doy_factor = delt_doy / range_doy
            cur = round(doy_factor * range_sr + pre)

            out_arr_cur[i] = cur
            out_arr_meta_idx[i] = const.META_FILL_VALUE  # set fill value for meta img
            out_arr_meta_doy[i] = const.META_FILL_VALUE

        return out_arr_cur, out_arr_meta_idx, out_arr_meta_doy

    def remove_max_band_vals(self, df_all):
        logger.info("remove_max_band_vals...")

        df_band = df_all.filter(regex="val_img_", axis=1)
        df_doy = df_all.filter(regex="doy_img_", axis=1)
        df_idx = df_all.filter(regex="idx_img_", axis=1)
        df_qa = df_all.filter(regex="qa_img_", axis=1)

        df_band = nb_util.replace_df(df_band, [self.info.nodata], np.nan)
        all_nan_idx = df_band[df_band.isnull().all(axis=1)].index

        # remove max in case cloudy artifacts remains
        _, _, arr_max_idx, _ = data_util.get_arr_nmax_nmin(df_band, nth=1)
        arr_vals = nb_util.replace_at_col_idx(df_band.to_numpy(), arr_max_idx, np.nan)
        df_band = pd.DataFrame(index=df_band.index, data=arr_vals, columns=df_band.columns)

        # ---------- reset NoData for all-nan pixels
        df_band.loc[all_nan_idx] = np.full((len(df_band.columns),), self.info.nodata, dtype=self.info.dtype)
        df_doy.loc[all_nan_idx] = np.full((len(df_doy.columns),), self.meta_doy_info.nodata,
                                          dtype=self.meta_doy_info.dtype)
        df_idx.loc[all_nan_idx] = np.full((len(df_idx.columns),), self.meta_idx_info.nodata,
                                          dtype=self.meta_idx_info.dtype)
        df_qa.loc[all_nan_idx] = np.full((len(df_qa.columns),), self.meta_qa_info.nodata, dtype=self.meta_qa_info.dtype)

        df_all_res = pd.concat([df_band, df_doy, df_idx, df_qa], axis=1)
        return df_all_res

    def do_fill_gap(self, df_all: pd.DataFrame, tgt_interval: CompositeInterval):
        # cols = df_all.columns
        logger.info("_check_tgt_interval")
        self._check_tgt_interval(tgt_interval)
        # 1. build input df
        logger.info("_build_df_of_interval")
        df_in, pre_img_cols, pre_doy_img_cols, pre_qa_img_cols, nxt_img_cols, nxt_doy_img_cols, nxt_qa_img_cols, \
            pre_year_cols, nxt_year_cols = self._build_df_of_interval(df_all, tgt_interval)
        # 2. get pre/nxt img and doy candidates by QA, set tgt and qa info
        logger.info("_select_candidates")
        df_candidates = self._select_candidates(df_in, pre_img_cols, pre_doy_img_cols, pre_qa_img_cols,
                                                nxt_img_cols, nxt_doy_img_cols, nxt_qa_img_cols,
                                                pre_year_cols, nxt_year_cols)

        # 3. gap filling
        arr_pre = df_candidates[const.STR_PRE_IMG].values
        arr_cur = df_candidates[const.STR_CUR_IMG].values
        arr_nxt = df_candidates[const.STR_NXT_IMG].values
        # composite day of year, pixel-based
        arr_pre_doy = df_candidates[const.STR_PRE_DOY_IMG].values
        arr_pre_year = df_candidates[const.STR_PRE_YEAR].values
        arr_nxt_doy = df_candidates[const.STR_NXT_DOY_IMG].values
        arr_nxt_year = df_candidates[const.STR_NXT_YEAR].values
        arr_cur_meta_idx = df_candidates[const.STR_CUR_META_IDX_IMG].values
        arr_cur_meta_doy = df_candidates[const.STR_CUR_META_DOY_IMG].values
        arr_cur_target = df_candidates[const.STR_TGT].values
        arr_qa = df_candidates[const.STR_QA].values

        logger.info("_core_fill_gap")
        comp_interval_num = self.comp.rule.interval
        tgt_year = tgt_interval.year
        # interpolate to current doy as the middle day during current interval
        cur_doy = round(comp_interval_num * (tgt_interval.nth - 0.5))
        res_arr_cur, res_arr_meta_idx, res_arr_meta_doy = self._nb_linear_iterp(arr_pre, arr_cur, arr_nxt,
                                                                                arr_pre_doy, arr_nxt_doy, cur_doy,
                                                                                arr_cur_meta_idx, arr_cur_meta_doy,
                                                                                arr_cur_target,
                                                                                arr_pre_year, arr_nxt_year, tgt_year)


        logger.info("_replace nan with nodata")
        res_arr_qa = arr_qa
        res_arr_cur = nb_util.replace_1d(res_arr_cur, [np.nan], self.info.nodata)
        res_arr_meta_idx = nb_util.replace_1d(res_arr_meta_idx, [np.nan], self.meta_idx_info.nodata)
        res_arr_meta_doy = nb_util.replace_1d(res_arr_meta_doy, [np.nan], self.meta_doy_info.nodata)
        res_arr_qa = nb_util.replace_1d(res_arr_qa, [np.nan], self.meta_qa_info.nodata)

        return res_arr_cur, res_arr_meta_idx, res_arr_meta_doy, res_arr_qa

    def _build_df_of_interval(self, df_all: DataFrame, tgt_comp_intv: CompositeInterval):
        self._check_tgt_interval(tgt_comp_intv)
        """ build input df for target interval """
        comp_gap_fill_intv = self.comp.rule.gap_fill_interval
        df_in = pd.DataFrame()
        cnt = 0
        pre_img_cols = []
        pre_doy_img_cols = []
        pre_qa_img_cols = []
        pre_year_cols = []
        nxt_img_cols = []
        nxt_doy_img_cols = []
        nxt_qa_img_cols = []
        nxt_year_cols = []

        # -------------------------- get sorted candidates -----------------------
        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,27
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        # NOTE:
        #   apart from the doy value, we also need the year value for across-year delta_doy calculation
        #   e.g., 2021.50 - 2022.03, the year value is needed to calculate the range of doy for gap-filling
        can_comp_intvs, _, _ = comp_util.get_candi_comp_intv_for_gap_fill(tgt_comp_intv)
        for i in range(0, comp_gap_fill_intv):
            cnt += 1
            # previous images candidates to be used
            candidate = can_comp_intvs[comp_gap_fill_intv - i - 1]
            if candidate < self.min_candi_comp_intv:
                logger.debug(f"pre_candidate ({candidate}) < min_valid_interval ({self.min_candi_comp_intv}), "
                             f"skip it as a pre_img")
            else:
                year = candidate.year
                nth = candidate.nth
                val_col = f"val_img_{year:04d}_{nth:02d}"
                if val_col not in df_all.columns:
                    logger.warning(f"pre_candidate ({candidate}) missing from df_all, skip it as a pre_img")
                else:
                    # df column names
                    pre_img_col = f"{const.STR_PRE_IMG}_{cnt:02d}"
                    pre_doy_img_col = f"{const.STR_PRE_DOY_IMG}_{cnt:02d}"
                    pre_qa_img_col = f"{const.STR_PRE_QA_IMG}_{cnt:02d}"
                    pre_year_col = f"{const.STR_PRE_YEAR}_{cnt:02d}"
                    pre_img_cols.append(pre_img_col)
                    pre_doy_img_cols.append(pre_doy_img_col)
                    pre_qa_img_cols.append(pre_qa_img_col)
                    pre_year_cols.append(pre_year_col)
                    # df column values
                    df_in[pre_img_col] = df_all[val_col]
                    df_in[pre_doy_img_col] = df_all[f"doy_img_{year:04d}_{nth:02d}"]
                    df_in[pre_qa_img_col] = df_all[f"qa_img_{year:04d}_{nth:02d}"]
                    df_in[pre_year_col] = year
                    df_in[pre_year_col] = df_in[pre_year_col].astype(np.int16)

            # next images candidates to be used
            candidate = can_comp_intvs[comp_gap_fill_intv + i + 1]
            if candidate > self.max_candi_comp_intv:
                logger.debug(f"next_candidate ({candidate}) > max_valid_interval ({self.max_candi_comp_intv}), "
                             f"skip it as a nxt_img")
            else:
                year = candidate.year
                nth = candidate.nth
                val_col = f"val_img_{year:04d}_{nth:02d}"
                if val_col not in df_all.columns:
                    logger.warning(f"next_candidate ({candidate}) missing from df_all, skip it as a nxt_img")
                else:
                    # df column names
                    nxt_img_col = f"{const.STR_NXT_IMG}_{cnt:02d}"
                    nxt_doy_img_col = f"{const.STR_NXT_DOY_IMG}_{cnt:02d}"
                    nxt_qa_img_col = f"{const.STR_NXT_QA_IMG}_{cnt:02d}"
                    nxt_year_col = f"{const.STR_NXT_YEAR}_{cnt:02d}"
                    nxt_img_cols.append(nxt_img_col)
                    nxt_doy_img_cols.append(nxt_doy_img_col)
                    nxt_qa_img_cols.append(nxt_qa_img_col)
                    nxt_year_cols.append(nxt_year_col)
                    # df column values
                    df_in[nxt_img_col] = df_all[val_col]
                    df_in[nxt_doy_img_col] = df_all[f"doy_img_{year:04d}_{nth:02d}"]
                    df_in[nxt_qa_img_col] = df_all[f"qa_img_{year:04d}_{nth:02d}"]
                    df_in[nxt_year_col] = year
                    df_in[nxt_year_col] = df_in[nxt_year_col].astype(np.int16)

        tgt_year = tgt_comp_intv.year
        tgt_nth = tgt_comp_intv.nth
        df_in[const.STR_CUR_IMG] = df_all[f"val_img_{tgt_year:04d}_{tgt_nth:02d}"]
        df_in[const.STR_CUR_META_DOY_IMG] = df_all[f"doy_img_{tgt_year:04d}_{tgt_nth:02d}"]
        df_in[const.STR_CUR_META_QA_IMG] = df_all[f"qa_img_{tgt_year:04d}_{tgt_nth:02d}"]
        df_in[const.STR_CUR_META_IDX_IMG] = df_all[f"idx_img_{tgt_year:04d}_{tgt_nth:02d}"]
        return df_in, pre_img_cols, pre_doy_img_cols, pre_qa_img_cols, \
            nxt_img_cols, nxt_doy_img_cols, nxt_qa_img_cols, pre_year_cols, nxt_year_cols

    def _is_thermal_band(self):
        comp_imgs = getattr(self, "comp_imgs", None)
        if not comp_imgs:
            return False
        sample_name = os.path.basename(comp_imgs[0].band_file)
        return (
            f".{const.HLS_SR_TIR1}." in sample_name
            or f".{const.HLS_SR_TIR2}." in sample_name
            or f".{const.HLS_L30_TIR1}." in sample_name
            or f".{const.HLS_L30_TIR2}." in sample_name
        )

    def _select_candidates(self, df_in, pre_img_cols, pre_doy_img_cols, pre_qa_img_cols,
                           nxt_img_cols, nxt_doy_img_cols, nxt_qa_img_cols,
                           pre_year_cols, nxt_year_cols):
        logger.debug("_select_candidates pre replace with nan numba")
        band_nd_vals = [float(v) for v in (self.comp.invalid_data if (self.comp and self.comp.invalid_data) else [self.info.nodata])]
        doy_nd_vals = [float(self.meta_doy_info.nodata), float(const.Zero)]
        qa_nd_vals = [float(self.meta_qa_info.nodata)]
        is_thermal = self._is_thermal_band()
        n_rows = len(df_in)

        if len(pre_img_cols) > 0:
            arr_pre_bands = nb_util.replace(df_in[pre_img_cols].to_numpy(), band_nd_vals, np.nan)
            if not is_thermal:
                # filter out-of-range optical values BEFORE candidate selection so fallback neighbors can be used
                arr_pre_bands[(arr_pre_bands < 0) | (arr_pre_bands > 10000)] = np.nan
            arr_pre_doys = nb_util.replace(df_in[pre_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)
            arr_pre_qas = nb_util.replace(df_in[pre_qa_img_cols].to_numpy(), qa_nd_vals, np.nan)
            arr_pre_years = df_in[pre_year_cols].to_numpy()
            logger.debug("_select_candidates pre")
            out_arr_pre_band, out_arr_pre_doy, out_arr_pre_qa, out_arr_pre_year = self._nb_get_candidates(
                arr_pre_bands, arr_pre_doys, arr_pre_qas, arr_pre_years)
        else:
            out_arr_pre_band = np.full((n_rows,), np.nan)
            out_arr_pre_doy = np.full((n_rows,), np.nan)
            out_arr_pre_qa = np.full((n_rows,), np.nan)
            out_arr_pre_year = np.full((n_rows,), 0, dtype=np.int16)

        if len(nxt_img_cols) > 0:
            logger.debug("_select_candidates nxt replace with nan numba")
            arr_nxt_bands = nb_util.replace(df_in[nxt_img_cols].to_numpy(), band_nd_vals, np.nan)
            if not is_thermal:
                arr_nxt_bands[(arr_nxt_bands < 0) | (arr_nxt_bands > 10000)] = np.nan
            arr_nxt_doys = nb_util.replace(df_in[nxt_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)
            arr_nxt_qas = nb_util.replace(df_in[nxt_qa_img_cols].to_numpy(), qa_nd_vals, np.nan)
            arr_nxt_years = df_in[nxt_year_cols].to_numpy()
            logger.debug("_select_candidates nxt")
            out_arr_nxt_band, out_arr_nxt_doy, out_arr_nxt_qa, out_arr_nxt_year = self._nb_get_candidates(
                arr_nxt_bands, arr_nxt_doys, arr_nxt_qas, arr_nxt_years)
        else:
            out_arr_nxt_band = np.full((n_rows,), np.nan)
            out_arr_nxt_doy = np.full((n_rows,), np.nan)
            out_arr_nxt_qa = np.full((n_rows,), np.nan)
            out_arr_nxt_year = np.full((n_rows,), 0, dtype=np.int16)

        logger.debug("set_fill_tgt_and_qa_simple replace with nan numba")
        arr_cur = nb_util.replace_1d(df_in[const.STR_CUR_IMG].to_numpy(), band_nd_vals, np.nan)
        arr_cur_qa = nb_util.replace_1d(df_in[const.STR_CUR_META_QA_IMG].to_numpy(), qa_nd_vals, np.nan)

        if not is_thermal:
            logger.debug("_select_candidates data_util.valid_range [0, 10000]")
            arr_cur = data_util.valid_range(arr_cur, np.nan)

        logger.debug("set_fill_tgt_and_qa_simple")
        arr_tgt, arr_qa = self._nb_set_tgt_qa(arr_cur, arr_cur_qa,
                                              out_arr_pre_band, out_arr_pre_doy, out_arr_pre_qa,
                                              out_arr_nxt_band, out_arr_nxt_doy, out_arr_nxt_qa)

        df_res = pd.DataFrame(index=df_in.index)
        df_res[const.STR_TGT] = arr_tgt
        df_res[const.STR_QA] = arr_qa
        df_res[const.STR_CUR_IMG] = arr_cur
        df_res[const.STR_CUR_META_IDX_IMG] = df_in[const.STR_CUR_META_IDX_IMG]
        df_res[const.STR_CUR_META_DOY_IMG] = df_in[const.STR_CUR_META_DOY_IMG]
        df_res[const.STR_CUR_META_QA_IMG] = arr_cur_qa

        df_res[const.STR_PRE_IMG] = out_arr_pre_band
        df_res[const.STR_PRE_DOY_IMG] = out_arr_pre_doy
        df_res[const.STR_PRE_QA_IMG] = out_arr_pre_qa
        df_res[const.STR_PRE_YEAR] = out_arr_pre_year

        df_res[const.STR_NXT_IMG] = out_arr_nxt_band
        df_res[const.STR_NXT_DOY_IMG] = out_arr_nxt_doy
        df_res[const.STR_NXT_QA_IMG] = out_arr_nxt_qa
        df_res[const.STR_NXT_YEAR] = out_arr_nxt_year

        return df_res


class LinearGapFillImgYearsSpace(ImgSpace):
    """ image space for gap filling on composite images
        1. with different composite frequency, the temporal window to select candidates for linear interpolation might
            be different
            a. for monthly composite 3 intervals could be used (1 previous image and 1 next image for current image)
            b. for 15-d composite, 5 intervals could be used (2 previous images and 2 next images for current image)
            c. for 10-d composite, 7 intervals could be used (3 previous images and 3 next images for current image)
        2. read all intervals of val/doy/idx images at once into memory,
            then select required columns in df_all for interpolation
    """

    def __init__(self, sat: Satellite, comp: Composite, comp_imgs: List[CompImg],
                 tgt_comp_intervals: List[CompositeInterval]):
        self.comp = comp
        self.tgt_comp_intvs = tgt_comp_intervals
        self.comp_imgs = comp_imgs
        self.n_val = len(comp_imgs)
        self.meta_idx_info = ImgBasicInfo(file=None)
        self.meta_doy_info = ImgBasicInfo(file=None)

        dict_file_paths = {}
        years = set()
        comp_intvs = []
        min_candi_comp_intv = comp_imgs[0].comp_intv
        max_candi_comp_intv = comp_imgs[0].comp_intv
        min_comp_img = comp_imgs[0]
        max_comp_img = comp_imgs[0]
        self.intv_str_comp_img_dict = {}
        for i in range(0, self.n_val):
            img = self.comp_imgs[i]
            cur_comp_intv = img.comp_intv
            year = cur_comp_intv.year
            nth = cur_comp_intv.nth
            dict_file_paths[f"val_img_{year:04d}_{nth:02d}"] = img.band_file
            dict_file_paths[f"doy_img_{year:04d}_{nth:02d}"] = img.doy_file
            dict_file_paths[f"idx_img_{year:04d}_{nth:02d}"] = img.idx_file
            years.add(year)
            comp_intvs.append(cur_comp_intv)
            if cur_comp_intv < min_candi_comp_intv:
                min_candi_comp_intv = cur_comp_intv
                min_comp_img = img
            if cur_comp_intv > max_candi_comp_intv:
                max_candi_comp_intv = cur_comp_intv
                max_comp_img = img
            self.intv_str_comp_img_dict[cur_comp_intv.to_string()] = img

        self.candi_comp_intvs = comp_intvs
        self.max_candi_comp_intv = max_candi_comp_intv  # valid maximum interval
        self.min_candi_comp_intv = min_candi_comp_intv  # valid minimum interval
        self.min_comp_img = min_comp_img  # valid maximum interval
        self.max_comp_img = max_comp_img  # valid minimum interval

        self.within_a_year = False
        if len(years) > 1:
            self.within_a_year = True

        super().__init__(sat=sat, dict_file_paths=dict_file_paths)
        self._check()

    def remove_max_band_vals(self, df_all):
        logger.info("metrics.remove_max_band_vals...")

        df_band = df_all.filter(regex="val_img_", axis=1)
        df_doy = df_all.filter(regex="doy_img_", axis=1)
        df_idx = df_all.filter(regex="idx_img_", axis=1)

        df_band = nb_util.replace_df(df_band, [self.info.nodata], np.nan)
        all_nan_idx = df_band[df_band.isnull().all(axis=1)].index

        # remove max in case cloudy artifacts remains
        _, _, arr_max_idx, _ = data_util.get_arr_nmax_nmin(df_band, nth=1)
        arr_vals = nb_util.replace_at_col_idx(df_band.to_numpy(), arr_max_idx, np.nan)
        df_band = pd.DataFrame(index=df_band.index, data=arr_vals, columns=df_band.columns)

        # ---------- reset NoData for all-nan pixels
        df_band.loc[all_nan_idx] = np.full((len(df_band.columns),), self.info.nodata, dtype=self.info.dtype)
        df_doy.loc[all_nan_idx] = np.full((len(df_doy.columns),), self.meta_doy_info.nodata,
                                          dtype=self.meta_doy_info.dtype)
        df_idx.loc[all_nan_idx] = np.full((len(df_idx.columns),), self.meta_idx_info.nodata,
                                          dtype=self.meta_idx_info.dtype)

        df_all_res = pd.concat([df_band, df_doy, df_idx], axis=1)
        return df_all_res

    def get_comp_img_by_intv(self, intv: CompositeInterval):
        return self.intv_str_comp_img_dict[intv.to_string()]

    def _check(self):
        for img in self.comp_imgs:
            img.check_file_existence()
        self.read_basic_info()

    def read_basic_info(self):
        if self.is_basic_read:
            return
        img = self.comp_imgs[0]
        self.info = ImgBasicInfo(img.band_file)
        self.meta_idx_info = ImgBasicInfo(img.idx_file)
        self.meta_doy_info = ImgBasicInfo(img.doy_file)
        self.is_basic_read = True

    def _check_tgt_interval(self, tgt_comp_intv: CompositeInterval):
        if not (self.min_candi_comp_intv < tgt_comp_intv < self.max_candi_comp_intv):
            raise ValueError(f"tgt_interval ({tgt_comp_intv}) is not in the valid range, min_valid_interval: "
                             f"{self.min_candi_comp_intv}, max_valid_interval: {self.max_candi_comp_intv}, boundary "
                             f"interval should be excluded.")

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_get_candidates(arr, arr_doys, arr_years):
        """
        get candidates for filling
        @param arr: band values
        @param arr_doys: doy values
        @param arr_years: year values
        @return:
        """
        (n_row, n_col) = arr.shape
        out_arr_band = np.empty((n_row,))
        out_arr_doy = np.empty((n_row,))
        out_arr_year = np.empty((n_row,))

        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,37
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        for i in range(0, n_row):
            row_bands = arr[i]
            col_idx = 0
            # found minimum column idx with valid data (the closest pre/nxt obs for gap-filling), and break
            for j in range(0, n_col):
                if not math.isnan(row_bands[j]):
                    col_idx = j
                    break
            out_arr_band[i] = row_bands[col_idx]
            out_arr_doy[i] = arr_doys[i][col_idx]
            out_arr_year[i] = arr_years[i][col_idx]
        return out_arr_band, out_arr_doy, out_arr_year

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_set_tgt(arr_cur, arr_pre, arr_pre_doy, arr_nxt, arr_nxt_doy):
        """
        @param arr_cur:
        @param arr_pre:
        @param arr_pre_doy:
        @param arr_nxt:
        @param arr_nxt_doy:
        @return:
        """
        n_row = len(arr_cur)
        out_arr_tgt = np.empty((n_row,), dtype=np.bool_)
        for i in range(0, n_row):
            out_arr_tgt[i] = False

            # current image is nan or zero
            tgt_invalid = math.isnan(arr_cur[i])
            # nan or zero in pre/nxt obs/doy
            pre_nxt_obs_invalid = math.isnan(arr_pre[i]) or math.isnan(arr_nxt[i])
            pre_nxt_doy_invalid = math.isnan(arr_pre_doy[i]) or math.isnan(arr_nxt_doy[i])
            # must condition for fill: pre/nxt band and doy is valid
            pre_nxt_valid = not pre_nxt_obs_invalid and not pre_nxt_doy_invalid

            # invalid data pixels to be filled (replaced by filled value from pre/nxt obs.)
            if tgt_invalid and pre_nxt_valid:
                out_arr_tgt[i] = True

        return out_arr_tgt

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_linear_iterp(arr_pre, arr_cur, arr_nxt,
                         arr_pre_doy, arr_nxt_doy, cur_doy: int,
                         arr_cur_meta_idx, arr_cur_meta_doy, arr_cur_target,
                         arr_pre_year, arr_nxt_year, tgt_year):
        """
        fill gaps
        @param arr_pre: array of previous image
        @param arr_cur: array of current image to be interpolated
        @param arr_nxt: array of next image
        @param arr_pre_doy: array of previous DOY image
        @param arr_nxt_doy: array of next DOY image
        @param cur_doy: array of current DOY image
        @param arr_cur_meta_idx: array of current meta idx image
        @param arr_cur_meta_doy: array of current meta DOY image
        @param arr_pre_year: array of previous year for each pixel
            (a tile may have pixels in different years for a compositing interval, for example, for the target weekly
            interval 2022.03, the previous image might come from 2022.51/52 or 2022.01/02)
        @param arr_nxt_year: array of next year for each pixel
        @param tgt_year: target year to be interpolated
        @return: arrays of band/idx/doy values
        """
        # linear interpolation to fill the timeseries gaps
        # Griffiths, P., et al. (2019). "Intra-annual reflectance composites from Sentinel-2 and Landsat for
        # national-scale crop and land cover mapping." Remote Sensing of Environment 220: 135-151.
        size = len(arr_cur)
        out_arr_cur = arr_cur
        out_arr_meta_idx = arr_cur_meta_idx
        out_arr_meta_doy = arr_cur_meta_doy
        for i in range(0, size):
            if not arr_cur_target[i]:
                continue
            # only process target pixels, we need to make sure that the set_fill_tgt() method has set the target and
            # correctly and all the target pixels are eligible for filling, otherwise, exceptions may be thrown
            nxt = arr_nxt[i]
            pre = arr_pre[i]
            range_sr = nxt - pre
            pre_year = arr_pre_year[i]
            nxt_year = arr_nxt_year[i]
            pre_doy = arr_pre_doy[i]
            nxt_doy = arr_nxt_doy[i]
            pre_year_days = nb_util.days_of_year(pre_year)

            # get range of doy for each pixel: 1. in same years, 2. in different years
            # assuming there are only 2 different years and the pre_year is always the earlier year
            if pre_year == nxt_year:  # same year
                range_doy = nxt_doy - pre_doy
            else:  # different year
                range_doy = pre_year_days - pre_doy + nxt_doy

            # get delt_doy
            if tgt_year == pre_year:  # same year
                delt_doy = cur_doy - pre_doy
            else:  # different year
                delt_doy = pre_year_days - pre_doy + cur_doy

            doy_factor = delt_doy / range_doy
            cur = doy_factor * range_sr + pre

            out_arr_cur[i] = cur
            out_arr_meta_idx[i] = const.META_FILL_VALUE  # set fill value for meta img
            out_arr_meta_doy[i] = const.META_FILL_VALUE

        return out_arr_cur, out_arr_meta_idx, out_arr_meta_doy

    def do_fill_gap(self, df_all, tgt_interval: CompositeInterval):
        logger.info("_check_tgt_interval")
        self._check_tgt_interval(tgt_interval)
        # 1. build input df
        logger.info("_build_df_of_interval")
        df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols, \
            pre_year_cols, nxt_year_cols = self._build_df_of_interval(df_all, tgt_interval)
        # 2. get pre/nxt img and doy candidates, set tgt info
        logger.info("_select_candidates")
        df_candidates = self._select_candidates(df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols,
                                                pre_year_cols, nxt_year_cols)
        # 3. gap filling
        arr_pre = df_candidates[const.STR_PRE_IMG].values
        arr_cur = df_candidates[const.STR_CUR_IMG].values
        arr_nxt = df_candidates[const.STR_NXT_IMG].values
        # composite day of year, pixel-based
        arr_pre_doy = df_candidates[const.STR_PRE_DOY_IMG].values
        arr_pre_year = df_candidates[const.STR_PRE_YEAR].values
        arr_nxt_doy = df_candidates[const.STR_NXT_DOY_IMG].values
        arr_nxt_year = df_candidates[const.STR_NXT_YEAR].values
        arr_cur_meta_idx = df_candidates[const.STR_CUR_META_IDX_IMG].values
        arr_cur_meta_doy = df_candidates[const.STR_CUR_META_DOY_IMG].values
        arr_cur_target = df_candidates[const.STR_TGT].values

        logger.info("_core_fill_gap")
        comp_interval_num = self.comp.rule.interval
        tgt_year = tgt_interval.year
        # interpolate to current doy as the middle day during current interval
        cur_doy = round(comp_interval_num * (tgt_interval.nth - 0.5))
        res_arr_cur, res_arr_meta_idx, res_arr_meta_doy = self._nb_linear_iterp(
            arr_pre, arr_cur, arr_nxt,
            arr_pre_doy, arr_nxt_doy, cur_doy,
            arr_cur_meta_idx, arr_cur_meta_doy, arr_cur_target,
            arr_pre_year, arr_nxt_year, tgt_year)

        logger.info("_replace nan with nodata")
        res_arr_cur = nb_util.replace_1d(res_arr_cur, [np.nan], self.info.nodata)
        res_arr_meta_idx = nb_util.replace_1d(res_arr_meta_idx, [np.nan], self.meta_idx_info.nodata)
        res_arr_meta_doy = nb_util.replace_1d(res_arr_meta_doy, [np.nan], self.meta_doy_info.nodata)

        return res_arr_cur, res_arr_meta_idx, res_arr_meta_doy

    def _build_df_of_interval(self, df_all: DataFrame, tgt_comp_intv: CompositeInterval):
        self._check_tgt_interval(tgt_comp_intv)
        """ build input df for target interval """
        comp_gap_fill_intv = self.comp.rule.gap_fill_interval
        df_in = pd.DataFrame()
        cnt = 0
        pre_img_cols = []
        pre_doy_img_cols = []
        pre_year_cols = []
        nxt_img_cols = []
        nxt_doy_img_cols = []
        nxt_year_cols = []

        # -------------------------- get sorted candidates -----------------------
        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,27
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        # NOTE:
        #   apart from the doy value, we also need the year value for across-year delta_doy calculation
        #   e.g., 2021.50 - 2022.03, the year value is needed to calculate the range of doy for gap-filling
        can_comp_intvs, _, _ = comp_util.get_candi_comp_intv_for_gap_fill(tgt_comp_intv)
        for i in range(0, comp_gap_fill_intv):
            cnt += 1
            # previous images candidates to be used
            candidate = can_comp_intvs[comp_gap_fill_intv - i - 1]
            if candidate < self.min_candi_comp_intv:
                logger.debug(f"pre_candidate ({candidate}) < min_valid_interval ({self.min_candi_comp_intv}), "
                             f"skip it as a pre_img")
            else:
                year = candidate.year
                nth = candidate.nth
                # df column names
                pre_img_col = f"{const.STR_PRE_IMG}_{cnt:02d}"
                pre_doy_img_col = f"{const.STR_PRE_DOY_IMG}_{cnt:02d}"
                pre_year_col = f"{const.STR_PRE_YEAR}_{cnt:02d}"
                pre_img_cols.append(pre_img_col)
                pre_doy_img_cols.append(pre_doy_img_col)
                pre_year_cols.append(pre_year_col)
                # df column values
                # columns = df_all.columns
                df_in[pre_img_col] = df_all[f"val_img_{year:04d}_{nth:02d}"]
                df_in[pre_doy_img_col] = df_all[f"doy_img_{year:04d}_{nth:02d}"]
                df_in[pre_year_col] = year
                df_in[pre_year_col] = df_in[pre_year_col].astype(np.int16)

            # next images candidates to be used
            candidate = can_comp_intvs[comp_gap_fill_intv + i + 1]
            if candidate > self.max_candi_comp_intv:
                logger.debug(f"next_candidate ({candidate}) > max_valid_interval ({self.max_candi_comp_intv}), "
                             f"skip it as a nxt_img")
            else:
                year = candidate.year
                nth = candidate.nth
                # df column names
                nxt_img_col = f"{const.STR_NXT_IMG}_{cnt:02d}"
                nxt_doy_img_col = f"{const.STR_NXT_DOY_IMG}_{cnt:02d}"
                nxt_year_col = f"{const.STR_NXT_YEAR}_{cnt:02d}"
                nxt_img_cols.append(nxt_img_col)
                nxt_doy_img_cols.append(nxt_doy_img_col)
                nxt_year_cols.append(nxt_year_col)
                # df column values
                df_in[nxt_img_col] = df_all[f"val_img_{year:04d}_{nth:02d}"]
                df_in[nxt_doy_img_col] = df_all[f"doy_img_{year:04d}_{nth:02d}"]
                df_in[nxt_year_col] = year
                df_in[nxt_year_col] = df_in[nxt_year_col].astype(np.int16)

        tgt_year = tgt_comp_intv.year
        tgt_nth = tgt_comp_intv.nth
        df_in[const.STR_CUR_IMG] = df_all[f"val_img_{tgt_year:02d}_{tgt_nth:02d}"]
        df_in[const.STR_CUR_META_DOY_IMG] = df_all[f"doy_img_{tgt_year:02d}_{tgt_nth:02d}"]
        df_in[const.STR_CUR_META_IDX_IMG] = df_all[f"idx_img_{tgt_year:02d}_{tgt_nth:02d}"]
        return df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols, pre_year_cols, nxt_year_cols

    def _select_candidates(self, df_in, pre_img_cols, pre_doy_img_cols,
                           nxt_img_cols, nxt_doy_img_cols,
                           pre_year_cols, nxt_year_cols):
        logger.debug("_select_candidates pre replace with nan numba")
        # band_nd_vals = list(map(int, [self.info.nodata, const.Zero]))
        band_nd_vals = [int(self.info.nodata), const.Zero]
        doy_nd_vals = [self.meta_doy_info.nodata]
        arr_pre_bands = nb_util.replace(df_in[pre_img_cols].to_numpy(), band_nd_vals, np.nan)
        arr_pre_doys = nb_util.replace(df_in[pre_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)

        arr_pre_years = df_in[pre_year_cols].to_numpy()
        logger.debug("_select_candidates pre")
        out_arr_pre_band, out_arr_pre_doy, out_arr_pre_year = self._nb_get_candidates(
            arr_pre_bands, arr_pre_doys, arr_pre_years)

        logger.debug("_select_candidates nxt replace with nan numba")
        arr_nxt_bands = nb_util.replace(df_in[nxt_img_cols].to_numpy(), band_nd_vals, np.nan)
        arr_nxt_doys = nb_util.replace(df_in[nxt_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)

        arr_nxt_years = df_in[nxt_year_cols].to_numpy()
        logger.debug("_select_candidates nxt")
        out_arr_nxt_band, out_arr_nxt_doy, out_arr_nxt_year = self._nb_get_candidates(
            arr_nxt_bands, arr_nxt_doys, arr_nxt_years)

        logger.debug("set_fill_tgt_simple replace with nan numba")
        arr_cur = nb_util.replace_1d(df_in[const.STR_CUR_IMG].to_numpy(), band_nd_vals, np.nan)

        logger.debug("set_fill_tgt_simple")
        arr_tgt = self._nb_set_tgt(arr_cur, out_arr_pre_band, out_arr_pre_doy, out_arr_nxt_band, out_arr_nxt_doy)

        df_res = pd.DataFrame(index=df_in.index)
        df_res[const.STR_TGT] = arr_tgt
        df_res[const.STR_CUR_IMG] = arr_cur
        df_res[const.STR_CUR_META_IDX_IMG] = df_in[const.STR_CUR_META_IDX_IMG]
        df_res[const.STR_CUR_META_DOY_IMG] = df_in[const.STR_CUR_META_DOY_IMG]

        df_res[const.STR_PRE_IMG] = out_arr_pre_band
        df_res[const.STR_PRE_DOY_IMG] = out_arr_pre_doy
        df_res[const.STR_PRE_YEAR] = out_arr_pre_year

        df_res[const.STR_NXT_IMG] = out_arr_nxt_band
        df_res[const.STR_NXT_DOY_IMG] = out_arr_nxt_doy
        df_res[const.STR_NXT_YEAR] = out_arr_nxt_year

        return df_res


class LinearGapFillImgSpace(ImgSpace):
    """ image space for gap filling on composite images
        1. with different composite frequency, the temporal window to select candidates for linear interpolation might
            be different
            a. for monthly composite 3 intervals could be used (1 previous image and 1 next image for current image)
            b. for 15-d composite, 5 intervals could be used (2 previous images and 2 next images for current image)
            c. for 10-d composite, 7 intervals could be used (3 previous images and 3 next images for current image)
        2. read all intervals of val/doy/idx images at once into memory,
            then select required columns in df_all for interpolation
    """

    def __init__(self, sat: Satellite, comp_rule: CompositeRule, intervals, val_imgs, doy_imgs, idx_imgs,
                 comp: Composite = None):
        self.comp = comp
        self.comp_rule = comp_rule
        self.intervals = intervals
        self.doy_imgs = doy_imgs
        self.idx_imgs = idx_imgs
        self.val_imgs = val_imgs
        self.n_val = len(intervals)
        self.max_valid_interval = max(intervals)  # valid maximum interval
        self.min_valid_interval = min(intervals)  # valid minimum interval

        self.meta_idx_info = ImgBasicInfo(file=None)
        self.meta_doy_info = ImgBasicInfo(file=None)

        dict_file_paths = {}
        for i in range(0, self.n_val):
            interval = intervals[i]
            dict_file_paths[f"val_img_{interval:02d}"] = val_imgs[i]
            dict_file_paths[f"doy_img_{interval:02d}"] = doy_imgs[i]
            dict_file_paths[f"idx_img_{interval:02d}"] = idx_imgs[i]

        super().__init__(sat=sat, dict_file_paths=dict_file_paths)
        self._check()

    def _check(self):
        n_doy = len(self.doy_imgs)
        n_idx = len(self.idx_imgs)
        if n_doy != self.n_val:
            raise ValueError(f"doy_imgs length ({n_doy}) != n_val ({self.n_val})")
        if n_idx != self.n_val:
            raise ValueError(f"idx_imgs length ({n_idx}) != n_val ({self.n_val})")
        all_files = self.val_imgs + self.doy_imgs + self.idx_imgs
        for f in all_files:
            if not file_util.exists(f):
                raise ValueError(f"file not exists: {f}")

        self.read_basic_info()

    def read_basic_info(self):
        if self.is_basic_read:
            return
        self.info = ImgBasicInfo(self.val_imgs[0])
        self.meta_idx_info = ImgBasicInfo(self.idx_imgs[0])
        self.meta_doy_info = ImgBasicInfo(self.doy_imgs[0])
        self.is_basic_read = True

    def _check_tgt_interval(self, tgt_interval):
        if not (self.min_valid_interval < tgt_interval < self.max_valid_interval):
            raise ValueError(f"tgt_interval ({tgt_interval}) is not in the valid range, min_valid_interval: "
                             f"{self.min_valid_interval}, max_valid_interval: {self.max_valid_interval}, boundary "
                             f"interval should be excluded.")

    def do_fill_gap(self, df_all, tgt_interval):
        logger.debug("_check_tgt_interval")
        self._check_tgt_interval(tgt_interval)
        # 1. build input df
        logger.debug("_build_df_of_interval")
        df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols = \
            self._build_df_of_interval(df_all, tgt_interval)
        # 2. get pre/nxt img and doy candidates
        logger.debug("_select_candidates")
        df_candidates = self._select_candidates(df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols)
        # 3. gap filling
        arr_pre = df_candidates[const.STR_PRE_IMG].values
        arr_cur = df_candidates[const.STR_CUR_IMG].values
        arr_nxt = df_candidates[const.STR_NXT_IMG].values
        # composite day of year, pixel-based
        arr_pre_doy = df_candidates[const.STR_PRE_DOY_IMG].values
        arr_nxt_doy = df_candidates[const.STR_NXT_DOY_IMG].values
        arr_cur_meta_idx = df_candidates[const.STR_CUR_META_IDX_IMG].values
        arr_cur_meta_doy = df_candidates[const.STR_CUR_META_DOY_IMG].values

        logger.debug("_core_fill_gap _nb_linear_iterp")
        comp_interval = self.comp_rule.interval
        cur_doy = comp_interval * (tgt_interval - 0.5)
        res_arr_cur, res_arr_meta_idx, res_arr_meta_doy = self._nb_linear_iterp(arr_pre, arr_cur, arr_nxt,
                                                                                arr_pre_doy, arr_nxt_doy, cur_doy,
                                                                                arr_cur_meta_idx, arr_cur_meta_doy)

        # TMP CODE 2023/03/04
        # normally, the range_doy should not be zero, US-S2 observed anomalies in 2019,
        # tmp solution: set as Nan
        # valid_doys = list(comp_util.get_doy_range(self.comp_rule, tgt_interval))
        # res_arr_cur, res_arr_meta_idx, res_arr_meta_doy = self._nb_linear_iterp_tmp(arr_pre, arr_cur, arr_nxt,
        #                                                                             arr_pre_doy, arr_nxt_doy, cur_doy,
        #                                                                             arr_cur_meta_idx, arr_cur_meta_doy,
        #                                                                            valid_doys)
        # TMP CODE end --- 2023/03/04, commented 2023/04/04

        logger.debug("_replace nan with nodata")
        res_arr_cur = nb_util.replace_1d(res_arr_cur, [np.nan], self.info.nodata)
        res_arr_meta_idx = nb_util.replace_1d(res_arr_meta_idx, [np.nan], self.meta_idx_info.nodata)
        res_arr_meta_doy = nb_util.replace_1d(res_arr_meta_doy, [np.nan], self.meta_doy_info.nodata)
        return res_arr_cur, res_arr_meta_idx, res_arr_meta_doy

    def _build_df_of_interval(self, df_all, tgt_interval):
        self._check_tgt_interval(tgt_interval)
        """ build input df for target interval """
        comp_gap_fill_interval = self.comp_rule.gap_fill_interval
        df_in = pd.DataFrame()
        cnt = 0
        pre_img_cols = []
        pre_doy_img_cols = []
        nxt_img_cols = []
        nxt_doy_img_cols = []

        # -------------------------- get candidates -----------------------
        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,27
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        for j in range(1, comp_gap_fill_interval + 1):
            cnt += 1
            # previous images candidates to be used
            pre_interval = tgt_interval - j
            pre_val_key = f"val_img_{pre_interval:02d}"
            pre_doy_key = f"doy_img_{pre_interval:02d}"
            if pre_interval < self.min_valid_interval or pre_val_key not in df_all.columns or pre_doy_key not in df_all.columns:
                logger.debug(f"pre_interval ({pre_interval}) unavailable (min={self.min_valid_interval}), "
                             f"skip it as a pre_img")
            else:
                # df column names
                pre_img_col = f"{const.STR_PRE_IMG}_{cnt:02d}"
                pre_doy_img_col = f"{const.STR_PRE_DOY_IMG}_{cnt:02d}"
                pre_img_cols.append(pre_img_col)
                pre_doy_img_cols.append(pre_doy_img_col)
                # df column values
                df_in[pre_img_col] = df_all[pre_val_key]
                df_in[pre_doy_img_col] = df_all[pre_doy_key]

            # next images candidates to be used
            nxt_interval = tgt_interval + j
            nxt_val_key = f"val_img_{nxt_interval:02d}"
            nxt_doy_key = f"doy_img_{nxt_interval:02d}"
            if nxt_interval > self.max_valid_interval or nxt_val_key not in df_all.columns or nxt_doy_key not in df_all.columns:
                logger.debug(f"nxt_interval ({nxt_interval}) unavailable (max={self.max_valid_interval}), "
                             f"skip it as a nxt_img")
            else:
                # df column names
                nxt_img_col = f"{const.STR_NXT_IMG}_{cnt:02d}"
                nxt_doy_img_col = f"{const.STR_NXT_DOY_IMG}_{cnt:02d}"
                nxt_img_cols.append(nxt_img_col)
                nxt_doy_img_cols.append(nxt_doy_img_col)
                # df column values
                df_in[nxt_img_col] = df_all[nxt_val_key]
                df_in[nxt_doy_img_col] = df_all[nxt_doy_key]

        df_in[const.STR_CUR_IMG] = df_all[f"val_img_{tgt_interval:02d}"]
        df_in[const.STR_CUR_META_DOY_IMG] = df_all[f"doy_img_{tgt_interval:02d}"]
        df_in[const.STR_CUR_META_IDX_IMG] = df_all[f"idx_img_{tgt_interval:02d}"]

        return df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_get_candidates(arr, arr_doys):
        """
        get candidates for filling
        @param arr: band values
        @param arr_doys: doy values
        @return:
        """
        (n_row, n_col) = arr.shape
        out_arr_band = np.empty((n_row,))
        out_arr_doy = np.empty((n_row,))

        # the index of pre/nxt imgs starts from 1, with the most recent interval as 1, for example: if the target
        # interval to be filled is 2021.40, then
        #   pre_img_01, pre_img_02, pre_img_03 as: 2021.39, 2021.38, 2021,37
        #   nxt_img_01, nxt_img_02, nxt_img_03 as: 2021.41, 2021,42, 2021,43
        for i in range(0, n_row):
            row_bands = arr[i]
            col_idx = 0
            # found minimum column idx with valid data (the closest pre/nxt obs for gap-filling), and break
            for j in range(0, n_col):
                if not math.isnan(row_bands[j]):
                    col_idx = j
                    break
            out_arr_band[i] = row_bands[col_idx]
            out_arr_doy[i] = arr_doys[i][col_idx]
        return out_arr_band, out_arr_doy

    def _select_candidates(self, df_in, pre_img_cols, pre_doy_img_cols, nxt_img_cols, nxt_doy_img_cols):
        """ select valid previous/next candidates and corresponding doy values """
        logger.debug("_select_candidates pre replace with nan numba")
        raw_band_nd = list(self.comp.invalid_data) if (hasattr(self, "comp") and self.comp and self.comp.invalid_data) else [self.info.nodata]
        band_nd_vals = [float(v) for v in raw_band_nd if v is not None]
        doy_nd_vals = [float(self.meta_doy_info.nodata)] if self.meta_doy_info.nodata is not None else []
        n_rows = len(df_in)

        if len(pre_img_cols) > 0:
            logger.debug("_select_candidates pre")
            arr_pre_bands = nb_util.replace(df_in[pre_img_cols].to_numpy(), band_nd_vals, np.nan)
            arr_pre_doys = nb_util.replace(df_in[pre_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)
            out_arr_pre_band, out_arr_pre_doy = self._nb_get_candidates(arr_pre_bands, arr_pre_doys)
        else:
            out_arr_pre_band = np.full((n_rows,), np.nan)
            out_arr_pre_doy = np.full((n_rows,), np.nan)

        if len(nxt_img_cols) > 0:
            logger.debug("_select_candidates nxt")
            arr_nxt_bands = nb_util.replace(df_in[nxt_img_cols].to_numpy(), band_nd_vals, np.nan)
            arr_nxt_doys = nb_util.replace(df_in[nxt_doy_img_cols].to_numpy(), doy_nd_vals, np.nan)
            out_arr_nxt_band, out_arr_nxt_doy = self._nb_get_candidates(arr_nxt_bands, arr_nxt_doys)
        else:
            out_arr_nxt_band = np.full((n_rows,), np.nan)
            out_arr_nxt_doy = np.full((n_rows,), np.nan)

        logger.debug("_replace with nan numba cur")
        arr_cur = nb_util.replace_1d(df_in[const.STR_CUR_IMG].to_numpy(), band_nd_vals, np.nan)

        df_res = pd.DataFrame()
        df_res[const.STR_CUR_IMG] = arr_cur
        df_res[const.STR_CUR_META_IDX_IMG] = df_in[const.STR_CUR_META_IDX_IMG]
        df_res[const.STR_CUR_META_DOY_IMG] = df_in[const.STR_CUR_META_DOY_IMG]
        df_res[const.STR_PRE_IMG] = out_arr_pre_band
        df_res[const.STR_PRE_DOY_IMG] = out_arr_pre_doy
        df_res[const.STR_NXT_IMG] = out_arr_nxt_band
        df_res[const.STR_NXT_DOY_IMG] = out_arr_nxt_doy

        return df_res

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_linear_iterp(arr_pre, arr_cur, arr_nxt,
                         arr_pre_doy, arr_nxt_doy, cur_doy: int,
                         arr_cur_meta_idx, arr_cur_meta_doy):
        """
        fill gaps
        @param arr_pre: array of previous image
        @param arr_cur: array of current image to be interpolated
        @param arr_nxt: array of next image
        @param arr_pre_doy: array of previous DOY image
        @param arr_nxt_doy: array of next DOY image
        @param cur_doy: array of current DOY image
        @param arr_cur_meta_idx: array of current meta idx image
        @param arr_cur_meta_doy: array of current meta DOY image
        @return: arrays of band/idx/doy/qa values
        """
        # linear interpolation to fill the timeseries gaps
        # Griffiths, P., et al. (2019). "Intra-annual reflectance composites from Sentinel-2 and Landsat for
        # national-scale crop and land cover mapping." Remote Sensing of Environment 220: 135-151.
        size = len(arr_cur)
        out_arr_cur = arr_cur.copy()
        out_arr_meta_idx = arr_cur_meta_idx.copy()
        out_arr_meta_doy = arr_cur_meta_doy.copy()
        for i in range(0, size):
            # only process target pixels, we need to make sure that the set_fill_tgt_qa() method has set the target and
            # qa correctly and all the target pixels are eligible for filling, otherwise, exceptions may be thrown
            cur = arr_cur[i]
            nxt = arr_nxt[i]
            pre = arr_pre[i]
            range_sr = nxt - pre
            pre_doy = arr_pre_doy[i]
            nxt_doy = arr_nxt_doy[i]

            tgt = math.isnan(cur) and not math.isnan(pre) and not math.isnan(nxt) and \
                  not math.isnan(pre_doy) and not math.isnan(nxt_doy)
            if not tgt:
                continue

            range_doy = nxt_doy - pre_doy
            delt_doy = cur_doy - pre_doy

            if range_doy <= 0:
                continue

            doy_factor = delt_doy / range_doy
            cur = round(doy_factor * range_sr + pre)

            out_arr_cur[i] = cur
            out_arr_meta_idx[i] = const.META_FILL_VALUE  # set fill value for meta img
            out_arr_meta_doy[i] = const.META_FILL_VALUE

        return out_arr_cur, out_arr_meta_idx, out_arr_meta_doy

    @staticmethod
    @nb.jit(nopython=True, cache=True)
    def _nb_linear_iterp_tmp(arr_pre, arr_cur, arr_nxt,
                             arr_pre_doy, arr_nxt_doy, cur_doy: int,
                             arr_cur_meta_idx, arr_cur_meta_doy, valid_doys):
        """
        fill gaps
        @param arr_pre: array of previous image
        @param arr_cur: array of current image to be interpolated
        @param arr_nxt: array of next image
        @param arr_pre_doy: array of previous DOY image
        @param arr_nxt_doy: array of next DOY image
        @param cur_doy: array of current DOY image
        @param arr_cur_meta_idx: array of current meta idx image
        @param arr_cur_meta_doy: array of current meta DOY image
        @return: arrays of band/idx/doy/qa values
        """
        # linear interpolation to fill the timeseries gaps
        # Griffiths, P., et al. (2019). "Intra-annual reflectance composites from Sentinel-2 and Landsat for
        # national-scale crop and land cover mapping." Remote Sensing of Environment 220: 135-151.
        size = len(arr_cur)
        out_arr_cur = arr_cur
        out_arr_meta_idx = arr_cur_meta_idx
        out_arr_meta_doy = arr_cur_meta_doy
        for i in range(0, size):
            # only process target pixels, we need to make sure that the set_fill_tgt_qa() method has set the target and
            # qa correctly and all the target pixels are eligible for filling, otherwise, exceptions may be thrown
            cur = arr_cur[i]
            nxt = arr_nxt[i]
            pre = arr_pre[i]
            range_sr = nxt - pre
            pre_doy = arr_pre_doy[i]
            nxt_doy = arr_nxt_doy[i]

            # TMP CODE start ---2023/03/04
            # normally, the range_doy should not be zero, US-S2 observed anomalies in 2019,
            # tmp solution: set as Nan
            out_cur_doy = out_arr_meta_doy[i]  # cur_doy_img has invalid doy, observed anomalies in 2019
            if (out_cur_doy not in valid_doys) or (not math.isnan(pre_doy) and nxt_doy == pre_doy):
                out_arr_cur[i] = const.Int16_NoData
                out_arr_meta_idx[i] = const.Int16_NoData
                out_arr_meta_doy[i] = const.Int16_NoData
                continue
            # TMP CODE end --- 2023/03/04

            tgt = math.isnan(cur) and not math.isnan(pre) and not math.isnan(nxt) and \
                  not math.isnan(pre_doy) and not math.isnan(nxt_doy)
            if not tgt:
                continue

            range_doy = nxt_doy - pre_doy
            delt_doy = cur_doy - pre_doy

            doy_factor = delt_doy / range_doy
            cur = doy_factor * range_sr + pre

            out_arr_cur[i] = cur
            out_arr_meta_idx[i] = const.META_FILL_VALUE  # set fill value for meta img
            out_arr_meta_doy[i] = const.META_FILL_VALUE

        return out_arr_cur, out_arr_meta_idx, out_arr_meta_doy

    def _core_fill_gap(self, arr_pre, arr_cur, arr_nxt,
                       arr_pre_doy, arr_nxt_doy, cur_doy: int,
                       arr_cur_meta_idx, arr_cur_meta_doy):
        """ fill gaps, return as dataframe
            the column df['cur'] should be writen as the output after linear interpolation
        """
        # linear interpolation to fill the timeseries gaps
        # Griffiths, P., et al. (2019). "Intra-annual reflectance composites from Sentinel-2 and Landsat for
        # national-scale crop and land cover mapping." Remote Sensing of Environment 220: 135-151.
        df = pd.DataFrame()
        # there could be nan in pre/nxt
        arr_pre[np.isnan(arr_pre)] = self.info.nodata
        arr_nxt[np.isnan(arr_nxt)] = self.info.nodata
        df['pre'] = arr_pre #.astype(self.info.dtype)
        df['cur'] = arr_cur #.astype(self.info.dtype)
        df['nxt'] = arr_nxt #.astype(self.info.dtype)
        df['range_sr'] = df['nxt'] - df['pre']

        doy_dtype = self.meta_doy_info.dtype
        df['pre_doy'] = arr_pre_doy.astype(doy_dtype)
        df['cur_doy'] = np.full(arr_pre_doy.shape, cur_doy, dtype=doy_dtype)
        df['nxt_doy'] = arr_nxt_doy.astype(doy_dtype)

        df['range_doy'] = df['nxt_doy'] - df['pre_doy']
        df['delt_doy'] = df['cur_doy'] - df['pre_doy']
        df['doy_factor'] = df['delt_doy'] / df['range_doy']

        nodata = self.info.nodata
        doy_nodata = self.meta_doy_info.nodata
        df_tgt = df[(df['cur'] == nodata) & (df['pre'] != nodata) & (df['nxt'] != nodata)
                    & (df['pre_doy'] != doy_nodata) & (df['nxt_doy'] != doy_nodata)]
        df.loc[df_tgt.index, 'cur'] = np.around(df_tgt['doy_factor'] * df_tgt['range_sr']) + df_tgt['pre']

        # set fill value for meta img
        idx_dtype = self.meta_idx_info.dtype
        df['meta_idx'] = arr_cur_meta_idx#.astype(idx_dtype)
        df['meta_doy'] = arr_cur_meta_doy#.astype(idx_dtype)
        df.loc[df_tgt.index, 'meta_idx'] = const.META_FILL_VALUE
        df.loc[df_tgt.index, 'meta_doy'] = const.META_FILL_VALUE

        res_arr_cur = df['cur'].to_numpy()#.astype(self.info.dtype)
        res_arr_meta_idx = df['meta_idx'].to_numpy()#.astype(idx_dtype)
        res_arr_meta_doy = df['meta_doy'].to_numpy()#.astype(doy_dtype)
        return res_arr_cur, res_arr_meta_idx, res_arr_meta_doy


class DegTilingImgSpace(ImgSpace):
    """image space for degree tiling"""

    def __init__(self, sat: Satellite, file_paths, with_sort=False):
        super().__init__(sat, file_paths, with_sort=with_sort)
        self.meta_utms = []
        self.comp_img_util = CompImgUtil(sat)

    def read_utms_list(self):
        if len(self.meta_utms) > 0:
            return self.meta_utms

        """ for S2, tiles are UTM, for degree tiling, tiles are 1x1 degree name """
        cnt = len(self.file_paths)
        tile_set = set()
        idx = -1
        for i in range(0, cnt):
            cur_file_path = self.file_paths[i]
            filename = file_util.get_filename_in_path(cur_file_path)
            tile = self.comp_img_util.parse_tile(filename)
            if tile in tile_set:
                continue
            idx += 1
            meta = DegTilingMetaUtm(idx=idx, utm=tile)
            self.meta_utms.append(meta)
            tile_set.add(tile)

        return self.meta_utms
