#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import logging

import cv2
import numpy as np
from osgeo import gdal

from awards.common import gdal_func
from awards.common.gdal_func import ImgBasicInfo

logger = logging.getLogger(__name__)
gdal.UseExceptions()

KERNEL_PIX_5 = np.ones((5, 5), np.uint8)
KERNEL_PIX_3 = np.ones((3, 3), np.uint8)


def kernel(pix):
    return np.ones((pix, pix), np.uint8)


def erode(infile, outfile, kernel=KERNEL_PIX_5, iterations=1):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    img_erosion = cv2.erode(img_arr, kernel, iterations=iterations)
    gdal_func.writeArr2Tif(outfile, img_erosion, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)


def dilate(infile, outfile, kernel=KERNEL_PIX_5, iterations=1):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    img_erosion = cv2.dilate(img_arr, kernel, iterations=iterations)
    gdal_func.writeArr2Tif(outfile, img_erosion, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)


def opening(infile, outfile, kernel=KERNEL_PIX_5):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    opening = cv2.morphologyEx(img_arr, cv2.MORPH_OPEN, kernel)
    gdal_func.writeArr2Tif(outfile, opening, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)


def closing(infile, outfile, kernel=KERNEL_PIX_5):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    img_closing = cv2.morphologyEx(img_arr, cv2.MORPH_CLOSE, kernel)
    gdal_func.writeArr2Tif(outfile, img_closing, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)


def closing_and_opening(infile, outfile, close_kernel=KERNEL_PIX_5, open_kernel=KERNEL_PIX_5):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    img_closing = cv2.morphologyEx(img_arr, cv2.MORPH_CLOSE, close_kernel)
    co = cv2.morphologyEx(img_closing, cv2.MORPH_OPEN, open_kernel)
    gdal_func.writeArr2Tif(outfile, co, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)


def opening_and_closing(infile, outfile, close_kernel=KERNEL_PIX_5, open_kernel=KERNEL_PIX_5):
    img_arr = gdal_func.readFile2Arr(infile)
    info = ImgBasicInfo(infile)
    img_opening = cv2.morphologyEx(img_arr, cv2.MORPH_OPEN, open_kernel)
    oc = cv2.morphologyEx(img_opening, cv2.MORPH_CLOSE, close_kernel)
    gdal_func.writeArr2Tif(outfile, oc, 1, info.nodata, info.gdal_dtype, info.geos, info.proj)
