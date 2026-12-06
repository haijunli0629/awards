#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import logging
import os
import tempfile
from enum import Enum

logger = logging.getLogger(__name__)

# --------------------------------- temporary directory -----------------------
TMP_DIR = f"{tempfile.gettempdir()}/_tmp_awards"
# TMP_DIR = f"Z:/_tmp_awards"
if not os.path.exists(TMP_DIR):
    os.makedirs(TMP_DIR, exist_ok=True)

# --------------------------------- gdal_calc.py -----------------------
GDAL_CALC_WIN = "python C:/Users/haijunli/Anaconda3/envs/s2/Scripts/gdal_calc.py"
GDAL_CALC_LINUX = "gdal_calc.py"
# GDAL_CALC_LINUX = "/root/anaconda3/envs/s2/bin/gdal_calc.py"

if os.name == 'nt':
    # logger.warning("running on windows...")
    GDAL_CALC = GDAL_CALC_WIN
else:
    GDAL_CALC = GDAL_CALC_LINUX

RANDOM_STATE = 42

# ------------------------------------  ESA S2 start ----------------------------------------------------------------
# SR_BAND_LIST = ["B04", "B8A", "B11"]  # for test
S2_BLUE = "B02"
S2_GREEN = "B03"
S2_RED = "B04"
S2_RED_EDGE_1 = "B05"
S2_RED_EDGE_2 = "B06"
S2_RED_EDGE_3 = "B07"
# ---------------------------
# comment on 2021-04-16
# the previous processing use B8A as the NIR, to build additional cloud mask, to make median NIR composite
# however, the later processing will use the "real" B08 as the NIR, to calculate VIs
# the processed SAFE dirs might need reprocess in the future.
# for now, just keep it as it was
#  - cloud mask & median NIR composite by B8A
#  - VIs calculation by B08
# ----------------------------
S2_NIR = "B08"
S2_NNIR = "B8A"
S2_SWIR1 = "B11"
S2_SWIR2 = "B12"

# no need to process coastal aerosol (B01), water vapor (B09) and cirrus (B10)
S2_SR_LIST = [S2_BLUE, S2_GREEN, S2_RED, S2_RED_EDGE_1, S2_RED_EDGE_2, S2_RED_EDGE_3,
              S2_NIR, S2_NNIR, S2_SWIR1, S2_SWIR2]
S2_SR_LIST_10m = [S2_BLUE, S2_GREEN, S2_RED, S2_NIR]
# for other bands, we already have those in 10m
S2_SR_LIST_20m = [S2_RED_EDGE_1, S2_RED_EDGE_2, S2_RED_EDGE_3, S2_NNIR, S2_SWIR1, S2_SWIR2]
# for other bands, we already have those in 10m
# not used yet, 2021-04-21
S2_SR_LIST_60m = S2_SR_LIST

NBAR_PREFIX = "NBAR_"
S2_NBAR_BAND_LIST = [NBAR_PREFIX + sr for sr in S2_SR_LIST]

ANGLES = "Angles"  # all angles in order: vaa/vza/saa/sza
ANGLE_VZA = "VZA"  # View zenith angle
ANGLE_VZA_MEAN = "VZA_Mean"  # View zenith angle
ANGLE_VAA = "VAA"  # View azimuth angle
ANGLE_VAA_MEAN = "VAA_Mean"  # View azimuth angle
ANGLE_SZA = "SZA"  # Solar zenith angle
ANGLE_SAA = "SAA"  # Solar azimuth angle

STR_FMASK = "Fmask"
STR_CLD_MSK = "CldMsk"
STR_QA = "Qa"
STR_SR = "SR"
STR_CLD_FMASK = "CldFmask"  # cloud mask from Fmask
STR_CLD_FMASK_CAT = "CldFmaskCat"  # cloud mask from Fmask, initial categories
STR_SCL = "SCL"  # final cloud mask
STR_CLD = "Cld"  # final cloud mask
STR_CLD_SCL = "CldSCL"  # cloud mask from SCL
STR_CLD_ADD = "CldAdd"  # additional cloud mask
STR_CLD_CMB = "CldCmb"  # combined cloud mask: scl mask + additional mask
STR_CLD_LIST = [STR_CLD_SCL, STR_CLD_ADD, STR_CLD_CMB, STR_CLD]

QA_CLOUD = 0
QA_CLEAR = 1  # 1 - clear pixels
QA_HA = 2  # 2 - high aerosol pixels retained (not replaced by filled value from clear pre/nxt obs.)
QA_NODATA = 255
QA_INTP_MISS_WITH_CLEAR = 31  # 31 - missing pixels to be filled by clear pixels
QA_INTP_MISS_WITH_HA = 32  # 32 - missing pixels to be filled by pixels containing high aerosol pixels
QA_INTP_HA_WITH_CLEAR = 33  # 33 - high aerosol pixels to be filled (replaced by filled value from clear pre/nxt obs.)

SAFE_SUFFIX = ".SAFE"
R10M = "10m"
R20M = "20m"
R60M = "60m"
CNT_JP2_R10M = 7
CNT_JP2_R20M = 13
CNT_JP2_R60M = 15

# threshold used for additional test to generate additional cloud mask
LIMIT_WHITENESS = 0.3
LIMIT_NIR_SWIR_RATIO = 1.4

# Bands order
# S2_BANDS_ORDER = {0: 'B1', 1: 'B2', 2: 'B3', 3: 'B4', 4: 'B5', 5: 'B6', 6: 'B7', 7: 'B8', 8: 'B8A',
#                   9: 'B9', 10: 'B10', 11: 'B11', 12: 'B12'}

# Bands order,
# no bands for SR:
# b01: Coastal Aerosol
# b09: water vapor
# b10: cirrus
S2_BANDS_ORDER = {1: S2_BLUE, 2: S2_GREEN, 3: S2_RED,
                  4: S2_RED_EDGE_1, 5: S2_RED_EDGE_2, 6: S2_RED_EDGE_3,
                  7: S2_NIR, 8: S2_NNIR,
                  11: S2_SWIR1, 12: S2_SWIR2}

# S2 baseline 4.00 DN shift since 01/25/2022
# https://sentinels.copernicus.eu/web/sentinel/technical-guides/sentinel-2-msi/processing-baseline
# BOA_ADD_OFFSET = -1000
BOA_ADD_OFFSET = 1000  # adjust DN = original DN - 1000
DN_SHIFT_BASELINE = "N0400"  # baseline >= 4.00
STR_HARMONIZED = "Harm"
# ------------------------------------  ESA S2 end ----------------------------------------------------------------


# ------------------------------------  ESA S1 end ----------------------------------------------------------------
S1_BAND_STR_LIST = ["VV", "VH"]
S1_NO_DATA = 0

# ------------------------------------  HLS S30 end ----------------------------------------------------------------
HLS_S30_AEROSOL = "B01"
HLS_S30_BLUE = "B02"
HLS_S30_GREEN = "B03"
HLS_S30_RED = "B04"
HLS_S30_RED_EDGE_1 = "B05"
HLS_S30_RED_EDGE_2 = "B06"
HLS_S30_RED_EDGE_3 = "B07"
HLS_S30_NIR = "B08"
HLS_S30_NNIR = "B8A"
HLS_S30_VAPOUR = "B09"  # water vapour, TOA Refl.
HLS_S30_CIRRUS = "B10"  # cirrus, TOA Refl.
HLS_S30_SWIR1 = "B11"
HLS_S30_SWIR2 = "B12"

HLS_S30_NBAR_LIST = [HLS_S30_AEROSOL,
                     HLS_S30_BLUE, HLS_S30_GREEN, HLS_S30_RED,
                     HLS_S30_RED_EDGE_1, HLS_S30_RED_EDGE_2, HLS_S30_RED_EDGE_3,
                     HLS_S30_NIR, HLS_S30_NNIR, HLS_S30_SWIR1, HLS_S30_SWIR2]

HLS_S30_ALL_BANDS = [HLS_S30_AEROSOL,
                     HLS_S30_BLUE, HLS_S30_GREEN, HLS_S30_RED,
                     HLS_S30_RED_EDGE_1, HLS_S30_RED_EDGE_2, HLS_S30_RED_EDGE_3,
                     HLS_S30_NIR, HLS_S30_NNIR, HLS_S30_VAPOUR, HLS_S30_CIRRUS, HLS_S30_SWIR1, HLS_S30_SWIR2]

HLS_S30_BAND_DICT = {
    "Aerosol": HLS_S30_AEROSOL,
    "Blue": HLS_S30_BLUE,
    "Green": HLS_S30_GREEN,
    "Red": HLS_S30_RED,
    "RedEdge1": HLS_S30_RED_EDGE_1,
    "RedEdge2": HLS_S30_RED_EDGE_2,
    "RedEdge3": HLS_S30_RED_EDGE_3,
    "Nir": HLS_S30_NIR,
    "Nnir": HLS_S30_NNIR,
    "Vapour": HLS_S30_VAPOUR,  # water vapour, TOA Refl.
    "Cirrus": HLS_S30_CIRRUS,  # cirrus, TOA Refl.
    "Swir1": HLS_S30_SWIR1,
    "Swir2": HLS_S30_SWIR2,
}
# ------------------------------------  HLS S30 end ----------------------------------------------------------------


HLS_All_BAND_STR_LIST = list(HLS_S30_BAND_DICT.keys()) + ["Tir1", "Tir2"]
HLS_REDGE_BAND_STR_LIST = ["RedEdge1", "RedEdge2", "RedEdge3"]
HLS_TIR_BAND_STR_LIST = ["Tir1", "Tir2"]  # Thermal Infrared bands
HLS_SR_BAND_STR_LIST = ["Blue", "Green", "Red", "RedEdge1", "RedEdge2", "RedEdge3",
                        "Nir", "Nnir", "Swir1", "Swir2", "Tir1", "Tir2"]

LANDSAT_ARD_BAND_DICT = {
    1: "Blue",
    2: "Green",
    3: "Red",
    4: "Nir",
    5: "Swir1",
    6: "Swir2",
    7: "BT",
    8: "QF"
}
LANDSAT_ARD_BAND_DICT_INV = {v: k for k, v in LANDSAT_ARD_BAND_DICT.items()}
LANDSAT_ARD_BAND_STR_LIST = list(LANDSAT_ARD_BAND_DICT.values())

HLS_SR_BLUE = "Blue"
HLS_SR_GREEN = "Green"
HLS_SR_RED = "Red"
HLS_SR_RED_EDGE_1 = "RedEdge1"
HLS_SR_RED_EDGE_2 = "RedEdge2"
HLS_SR_RED_EDGE_3 = "RedEdge3"
HLS_SR_NIR = "Nir"
HLS_SR_NNIR = "Nnir"
HLS_SR_SWIR1 = "Swir1"
HLS_SR_SWIR2 = "Swir2"
HLS_SR_TIR1 = "Tir1"
HLS_SR_TIR2 = "Tir2"

# ------------------------------------  HLS L30 end ----------------------------------------------------------------
HLS_L30_AEROSOL = "B01"
HLS_L30_BLUE = "B02"
HLS_L30_GREEN = "B03"
HLS_L30_RED = "B04"
HLS_L30_NNIR = "B05"
HLS_L30_SWIR1 = "B06"
HLS_L30_SWIR2 = "B07"
HLS_L30_CIRRUS = "B09"  # cirrus, TOA Refl.
HLS_L30_TIR1 = "B10"  # TOA TIR1
HLS_L30_TIR2 = "B11"  # TOA TIR2

HLS_L30_NBAR_LIST = [HLS_L30_AEROSOL,
                     HLS_L30_BLUE, HLS_L30_GREEN, HLS_L30_RED,
                     HLS_L30_NNIR, HLS_L30_SWIR1, HLS_L30_SWIR2]
HLS_L30_ALL_BANDS = [HLS_L30_AEROSOL,
                     HLS_L30_BLUE, HLS_L30_GREEN, HLS_L30_RED,
                     HLS_L30_NNIR, HLS_L30_SWIR1, HLS_L30_SWIR2,
                     HLS_L30_CIRRUS, HLS_L30_TIR1, HLS_L30_TIR2]
HLS_NO_DATA = -9999

# ------------------------------------  HLS L30 end ----------------------------------------------------------------
HLS_L30_BAND_DICT = {
    "Aerosol": HLS_L30_AEROSOL,
    "Blue": HLS_L30_BLUE,
    "Green": HLS_L30_GREEN,
    "Red": HLS_L30_RED,
    "Nnir": HLS_L30_NNIR,
    "Swir1": HLS_L30_SWIR1,
    "Swir2": HLS_L30_SWIR2,
    "Cirrus": HLS_L30_CIRRUS,  # cirrus, TOA Refl.
    "Tir1": HLS_L30_TIR1,
    "Tir2": HLS_L30_TIR2,
}


# ------------------------------------  common vars start ----------------------------------------------------------
# satellite datasource
class Satellite(Enum):
    S2 = "S2"  # sentinel-2
    HLS = "HLS"  # HLS v2.0
    L8 = "L8"  # Landsat-8
    S1 = "S1"


# sensors
class Sensor(Enum):
    S2 = "S2"  # sentinel-2
    L8 = "L8"  # Landsat-8
    L30 = "L30"  # HLS L30
    S30 = "S30"  # HLS S30


HLS_C30 = "C30"  # similar to L30/S30, C30 means the composite band from L30 and S30
HLS_D30 = "D30"  # similar to L30/S30, C30 means the daily from L30 and S30, without compositing
HLS_SENSORS = [Sensor.L30, Sensor.S30]
ALL_MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# some constants might be only used for ESA S2
VI_NBR = "NBR"
VI_NDTI = "NDTI"
VI_NDVI = "NDVI"
VI_NDWI = "NDWI"
VI_NDBI = "NDBI"
VI_NDSI = "NDSI"
VI_EVI = "EVI"
VI_SAVI = "SAVI"
VI_REP = "REP"
VI_IRECI = "IRECI"
VI_NIRv = "NIRv"
VI_SWSW = "SWSW"  # normalized ratio of SWIR1 and SWIR2: (SWIR1-SWRI2)/(SWIR1+SWIR2)
# for CHN mapping
# VI_BAND_LIST = [VI_NBR, VI_NDTI, VI_NDVI, VI_NDWI, VI_NDBI, VI_NDSI, VI_EVI, VI_SAVI, VI_REP, VI_IRECI]
# for US mapping (default VI subset when --vi_list is omitted)
VI_BAND_LIST = [VI_NDVI, VI_NDWI, VI_EVI, VI_SAVI, VI_REP, VI_NIRv, VI_SWSW]
ALL_VI_BAND_LIST = [VI_NBR, VI_NDTI, VI_NDVI, VI_NDWI, VI_NDBI, VI_NDSI, VI_EVI, VI_SAVI, VI_REP, VI_IRECI, VI_NIRv, VI_SWSW]
S2_NBAR_VI_LIST = [NBAR_PREFIX + vi for vi in VI_BAND_LIST]

DEM_ELEVATION = "Elevation"
DEM_SLOPE = "Slope"
DEM_ASPECT = "Aspect"
DEM_BAND_LIST = [DEM_ELEVATION, DEM_SLOPE, DEM_ASPECT]

TANDEM_ELEVATION = "dem10"
TANDEM_SLOPE = "slope10"
TANDEM_ASPECT = "aspect10"
TANDEM_BAND_LIST = [TANDEM_ELEVATION, TANDEM_SLOPE, TANDEM_ASPECT]

TANDEM_ELEVATION_30M = "dem30"
TANDEM_SLOPE_30M = "slope30"
TANDEM_ASPECT_30M = "aspect30"
TANDEM_BAND_30M_LIST = [TANDEM_ELEVATION_30M, TANDEM_SLOPE_30M, TANDEM_ASPECT_30M]

STR_ALL_OBS = "AllObs"
STR_VALID_OBS = "ValidObs"

# composite meta
# SUFFIX_META_SUCCESS = ".meta.success"

SUFFIX_MET_SUCCESS = ".metrics.success"
SUFFIX_FILL_SUCCESS = ".fill.success"
SUFFIX_ALL_IN_ONE_SUCCESS = ".all.in.one.success"
SUFFIX_PROCESS_ALL_SUCCESS = ".preprocess.all.success"
SUFFIX_PROCESS_CLD_SUCCESS = ".preprocess.cld.success"
SUFFIX_PROCESS_SR_SUCCESS = ".preprocess.sr.success"
SUFFIX_PROCESS_JP2_SUCCESS = ".preprocess.jp2.success"
SUFFIX_PROCESS_ANGLE_SUCCESS = ".preprocess.angle.success"
SUFFIX_PROCESS_FMASK_SUCCESS = ".preprocess.fmask.success"
SUFFIX_PROCESS_SCLMASK_SUCCESS = ".preprocess.sclmask.success"
SUFFIX_NBAR_SUCCESS = ".nbar.success"
SUFFIX_SR_MASKED_SUCCESS = ".sr.maskd.success"
SUFFIX_NBAR_MASKED_SUCCESS = ".nbar.maskd.success"
SUFFIX_DOWNLOAD_SUCCESS = ".download.success"
SUFFIX_COMPOSITE_SUCCESS = ".composite.success"
SUFFIX_VALID_BAND_SUCCESS = ".valid.band.success"
SUFFIX_VALID_VI_SUCCESS = ".valid.vi.success"
SUFFIX_VALID_FILL_BAND_SUCCESS = ".valid.fill.band.success"
SUFFIX_INTERPOLATION_SUCCESS = ".interpolation.success"
SUFFIX_BOUNDARY_SUCCESS = ".boundary.success"
SUFFIX_GEO_SUCCESS = ".geographic.success"
SUFFIX_TILING_SUCCESS = ".tiling.success"
SUFFIX_VALID_SUCCESS = ".valid.success"
SUFFIX_SRC_VALID_SUCCESS = ".src.valid.success"
SUFFIX_VALID_R10M_SUCCESS = ".valid.r10m.success"
SUFFIX_VI_SUCCESS = ".vi.success"
SUFFIX_CLIP_SUCCESS = ".clip.success"
SUFFIX_GSTMP = ".gstmp"
SUFFIX_JP2 = ".jp2"

SUFFIX_DELETE_SR = ".delete.sr"
SUFFIX_DELETE_JP2 = ".delete.jp2"
SUFFIX_DELETE_JP2_HARM = ".delete.jp2.harm"
SUFFIX_DELETE_ANGLE = ".delete.angle"
SUFFIX_DELETE_NBAR = ".delete.nbar"
SUFFIX_DELETE_NBAR_MSKED = ".delete.nbar.masked"
SUFFIX_DELETE_SR_MSKED = ".delete.sr.masked"
SUFFIX_DELETE_R20M_OUT = ".delete.r20m.out"

SUFFIX_VRTTMP = ".vrttmp"
SUFFIX_CSVTMP = ".csvtmp"
SUFFIX_TIFTMP = ".tiftmp"
SUFFIX_SHPTMP = ".shptmp"
SUFFIX_LOGTMP = ".logtmp"
PREFIX_TMP = "_tmp."
PREFIX_TMP_DIR = "_tmp.dir."

FLAG_NO_SRC = "NoSrc.flag"
FLAG_NO_VI = "NoVi.flag"
FLAG_NUM_OF_LOST_PACKS = "NumOfLostPacks.flag"
FLAG_GENERAL_QUALITY = "GeneralQuality.flag"

STR_META_GRANULE_LIST = "MetaGranuleList"
STR_META_UTM_LIST = "MetaUtmList"
STR_META_DOY = "MetaDoy"
STR_META_QA = "MetaQa"
STR_META_IDX = "MetaIdx"
STR_META_FILES = "MetaFiles"
STR_THUMB = "Thumb"

# STR_FILL_QA = "fill_qa"  # final QA code for each pixel in gap-filled images
STR_TGT = "target"
STR_CUR_IMG = "cur_img"
STR_PRE_IMG = "pre_img"
STR_NXT_IMG = "nxt_img"
STR_PRE_DOY_IMG = "pre_doy_img"
STR_PRE_YEAR = "pre_year"
STR_PRE_QA_IMG = "pre_qa_img"
STR_NXT_DOY_IMG = "nxt_doy_img"
STR_NXT_YEAR = "nxt_year"
STR_NXT_QA_IMG = "nxt_qa_img"
STR_CUR_META_IDX_IMG = "cur_meta_idx_img"
STR_CUR_META_DOY_IMG = "cur_meta_doy_img"
STR_CUR_META_QA_IMG = "cur_meta_qa_img"

COMPOSITE_FREQUENCY_USAGE = 'frequency values: \n ' \
                            '1y  -> 1  year \n' \
                            '1m  -> 1  month \n' \
                            '2w  -> 2  weeks \n' \
                            '15d -> 15 days \n' \
                            '10d -> 10 days \n' \
                            '1w -> 7 days \n'

Int16 = "Int16"
Int16_NoData = -32768
UInt16_NoData = 65535

Float32_NoData = -999.0

NoDataList = [-99999, 0, 65535, -32768]

# https://naturalatlas.github.io/node-gdal/classes/Constants%20(GDT).html#prop-gdal.GDT_Byte
GDT_Byte = "Byte"  # gdal byte is np.uint8
UInt8_NoData = 255

X_WINDOW_SIZE = 512
Y_WINDOW_SIZE = 512

META_FILL_VALUE = -1

Zero = 0

# ------------------------------------  common vars end ----------------------------------------------------------


# ------------------------------------  timeseries metrics ----------------------------------------------------------
M_2ND_MAX = "smax"
M_2ND_MIN = "smin"
M_MEDIAN = "median"
M_P90 = "p90"  # 90 percentile
M_P75 = "p75"  # 75 percentile
M_P50 = "p50"  # 50 percentile
M_P25 = "p25"  # 25 percentile
M_P10 = "p10"  # 25 percentile

M_AV90SMAX = "av90smax"  # average between 90p and 2nd max
M_STD90SMAX = "std90smax"  # standard error between 90p and 2nd max

M_AV75SMAX = "av75smax"  # average between 75p and 2nd max
M_STD75SMAX = "std75smax"  # standard error between 75p and 2nd max

M_AV50SMAX = "av50smax"  # average between 50p and 2nd max
M_STD50SMAX = "std50smax"  # standard error between 50p and 2nd max

M_AV2575 = "av2575"  # average between 25p and 75p
M_STD2575 = "std2575"  # standard error between 25p and 75p

M_AVSMIN50 = "avsmin50"  # average between 2nd min and 50p
M_STDSMIN50 = "stdsmin50"  # standard error between 2nd min and 50p

M_AVSMIN25 = "avsmin25"  # average between 2nd min and 25p
M_STDSMIN25 = "stdsmin25"  # standard error between 2nd min and 25p

M_AVSMIN10 = "avsmin10"  # average between 2nd min and 10p
M_STDSMIN10 = "stdsmin10"  # standard error between 2nd min and 10p

M_AMPSMAXSMIN = "ampsmaxsmin"  # amplitude (amp) between 2nd max and 2nd min
M_AMP7525 = "amp7525"  # amplitude (amp) between 75p and 25p
M_AMPSMAX75 = "ampsmax75"  # amplitude (amp) between 2nd max and 75p
M_AMPSMAX50 = "ampsmax50"  # amplitude (amp) between 2nd max and 50p
M_AMP50SMIN = "amp50smin"  # amplitude (amp) between 50p and 2nd min
M_AMP25SMIN = "amp25smin"  # amplitude (amp) between 25p and 2nd min

# ----------------------------- early season transformer related columns
# column names
COL_TGT = "target"
COL_CAND = "candidate"
COL_DEM10 = "dem10"
COL_ASPECT10 = "aspect10"
COL_SLOPE10 = "slope10"
COL_YEAR = "year"
COL_TILE_CTR_LON = "tile_ctr_lon"
COL_TILE_CTR_LAT = "tile_ctr_lat"
COL_IDX_ROW = "idx_row"
COL_IDX_COL = "idx_col"

# scale factor
# The GLAD ARD: r * 10000 + 10000, the [-10000, 10000] then becomes [0, 20000]
SCALE_GLAD_REF = 20000.0
SCALE_SLOPE = 90.0
SCALE_ASPECT = 360.0
SCALE_ELEVATION_CONUS = 4500.0

# feature names
COL_DEM30 = "dem30"
COL_ASPECT30 = "aspect30"
COL_SLOPE30 = "slope30"


# -------------------------------------- CDL class code
class CDL(Enum):
    Corn = 1
    Soybeans = 5
    Winter_Wheat = 24
    Fallow = 61
    Spring_Wheat = 23
    Alfalfa = 36
    Hay = 37
    Cotton = 2
    Sorghum = 4
    Durum_Wheat = 22
    Rice = 3
    Sugarcane = 45
    Sunflower = 6
    Dry_Beans = 42
    Sugarbeets = 41
    Peas = 53
    Peanuts = 10
    Barley = 21
    Millet = 29
    Canola = 31
    Rye = 27
    Dbl_WinWht_Cotton = 238
    Dbl_WinWht_Sorghum = 236
    Triticale = 205
    Dbl_Lettuce_Cotton = 232
    Flaxseed = 32
    Tobacco = 11


def non_crop_values(enum_cls, exclude):
    return [e.value for e in enum_cls if e != exclude]


# CDL_NON_CORN = non_crop_values(CDL, CDL.Corn)
# CDL_NON_SOY = non_crop_values(CDL, CDL.Soybeans)

CDL_CONFUSION_CORN = [
    CDL.Sugarbeets.value,
    CDL.Winter_Wheat.value,
    CDL.Spring_Wheat.value,
    CDL.Hay.value,
    CDL.Alfalfa.value,
    CDL.Cotton.value,
    CDL.Sorghum.value,
    CDL.Sunflower.value,
    CDL.Barley.value,
    CDL.Canola.value,
    CDL.Rye.value,
]

CDL_CONFUSION_SOY = [
    CDL.Sugarbeets.value,
    CDL.Winter_Wheat.value,
    CDL.Spring_Wheat.value,
    CDL.Hay.value,
    CDL.Alfalfa.value,
    CDL.Cotton.value,
    CDL.Sorghum.value,
    CDL.Sunflower.value,
    CDL.Barley.value,
    CDL.Dry_Beans.value,
    CDL.Peas.value,
    CDL.Peanuts.value,
    CDL.Canola.value,
]

# band names
BLUE = "blue"
GREEN = "green"
RED = "red"
NIR = "nir"
SWIR1 = "swir1"
SWIR2 = "swir2"
