#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/06/12 19:19
#
#
import logging
import os
import random

import numpy as np
import torch

# -------------------------------------------------
N_EPOCH = 100
# N_EPOCH = 10  # for test
N_WORKER = 0
PERSISTENT_WORKERS = False
# -------------------------------------------------
logger = logging.getLogger(__name__)

# --- Define sequence and static feature names ---
BANDS = [
    "band1", "band2", "band3", "band4", "band5", "band6"
]

VIS = [
    "NDVI", "NDWI", "NIRv", "SWSW"
]

# Define known bounds for CONUS and pixel indices
LON_MIN, LON_MAX = -125.0, -66.0
LAT_MIN, LAT_MAX = 24.0, 50.0
IDX_MIN, IDX_MAX = 0.0, 10000.0

N_SEQ = 10  # 16-day interval 9-18
N_CHANNEL = 6 + 4 # 6 bands + 4 VIs
N_STATIC = 3   # dem, slope, aspect; 4 + 4  # dem, slope, aspect, year, + tile_ctr_lon, tile_ctr_lat, idx_row, idx_col
N_CLASS = 3   # 0-other, 1-corn, 2-soy

CLASS_NAMES = ["Other", "Corn", "Soybean"]
CLASS_CORN = 1
CLASS_SOY = 2
CLASS_OTHER = 0
CLASS_CODES = [CLASS_OTHER, CLASS_CORN, CLASS_SOY]


COLLATE_FN = lambda x: list(zip(*x))
DEF_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"DEF_DEVICE: {DEF_DEVICE}")

# CHUNK_SIZE = 500
CHUNK_SIZE = 500_000

# default parameters for Transformer
DEF_LR = 1e-4
DEF_D_MODEL = 64
DEF_N_HEAD = 4
DEF_N_LAYERS = 4
DEF_BATCH_SIZE = 256
DEF_DROPOUT = 0.2

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
GEN = torch.Generator().manual_seed(SEED)

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

TRAIN_VAL_SPLIT = 0.8

# default settings for early stopping
PATIENCE = 10
MIN_DELTA = 0.0005

YEAR_17_23 = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
