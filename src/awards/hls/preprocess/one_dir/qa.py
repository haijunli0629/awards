#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/09/19 20:45
#
#



import logging
from itertools import chain

from awards.common import const, func
from awards.util import file_util, math_util

logger = logging.getLogger(__name__)


# initialize QA number sets
Cirrus_Vals = set()
No_Cirrus_Vals = set()

Cloud_Vals = set()
No_Cloud_Vals = set()

Adj_Cloud_Vals = set()
No_Adj_Cloud_Vals = set()

Cloud_Shadow_Vals = set()
No_Cloud_Shadow_Vals = set()

Snow_Vals = set()
No_Snow_Vals = set()

Water_Vals = set()
No_Water_Vals = set()

High_Aerosol_Vals = set()
Mod_Aerosol_Vals = set()
Low_Aerosol_Vals = set()
Clim_Aerosol_Vals = set()

Valid_Vals = set(range(0, 255))

logger.debug("QA category sets init...")
for i in range(0, 255):
    if math_util.is_odd_bit_at_idx(i, 0):
        Cirrus_Vals.add(i)
    else:
        No_Cirrus_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 1):
        Cloud_Vals.add(i)
    else:
        No_Cloud_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 2):
        Adj_Cloud_Vals.add(i)
    else:
        No_Adj_Cloud_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 3):
        Cloud_Shadow_Vals.add(i)
    else:
        No_Cloud_Shadow_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 4):
        Snow_Vals.add(i)
    else:
        No_Snow_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 5):
        Water_Vals.add(i)
    else:
        No_Water_Vals.add(i)

    if math_util.is_odd_bit_at_idx(i, 7) and math_util.is_odd_bit_at_idx(i, 6):  # 11
        High_Aerosol_Vals.add(i)
    elif not math_util.is_odd_bit_at_idx(i, 7) and math_util.is_odd_bit_at_idx(i, 6):  # 01
        Low_Aerosol_Vals.add(i)
    elif math_util.is_odd_bit_at_idx(i, 7) and not math_util.is_odd_bit_at_idx(i, 6):  # 10
        Mod_Aerosol_Vals.add(i)
    elif not math_util.is_odd_bit_at_idx(i, 7) and not math_util.is_odd_bit_at_idx(i, 6):  # 00
        Clim_Aerosol_Vals.add(i)

# 2023/01/04 high aerosol pixel are regarded as clear pixels
# tmp_cloudy_sets = [Cloud_Vals, Cloud_Shadow_Vals, Adj_Cloud_Vals, Cirrus_Vals, Snow_Vals, High_Aerosol_Vals]
tmp_cloudy_sets = [Cloud_Vals, Cloud_Shadow_Vals, Adj_Cloud_Vals, Cirrus_Vals, Snow_Vals]
Cloudy_Vals = set(chain.from_iterable(tmp_cloudy_sets))
Clear_Vals = Valid_Vals.difference(Cloudy_Vals)
# clear pixels include the high aerosol pixels, all other clear pixels apart from the high aerosol are in the
# highest quality, the quality of the all final clear pixels will be written in the QA layer
# 0 - cloudy
# 1 - great clear (the highest quality)
# 2 - high aerosol
GreatClear_Vals = Clear_Vals.difference(High_Aerosol_Vals)
Clear_High_Aerosol_Vals = High_Aerosol_Vals.difference(Cloudy_Vals)

logger.debug(f"clear_vals: {Clear_Vals}")
logger.debug(f"cloudy_vals: {Cloudy_Vals}")


def gen_cloud_mask(infile, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"generate_cloud_mask, outfile ({outfile}) exists, skip...")
        return

    func.mkdir_for_file(outfile)
    basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=Byte ' \
                '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
    expression = f"numpy.isin(A, {list(Cloudy_Vals)}) * 1 + numpy.isin(A, {list(Clear_Vals)}) * 0"
    cmd_args = f'-A "{infile}" --outfile="{outfile}" --calc="{expression}"'
    cmd = [basic_cmd + cmd_args]
    logger.debug(f"cmd: {cmd}")
    func.run_cmd(cmd, shell=True)


def gen_qa_layer(infile, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"gen_qa_layer, outfile ({outfile}) exists, skip...")
        return

    func.mkdir_for_file(outfile)
    basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=Byte ' \
                '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
    expression = f"numpy.isin(A, {list(Cloudy_Vals)}) * {const.QA_CLOUD} + " \
                 f"numpy.isin(A, {list(GreatClear_Vals)}) * {const.QA_CLEAR} + " \
                 f"numpy.isin(A, {list(Clear_High_Aerosol_Vals)}) * {const.QA_HA}"
    cmd_args = f'-A "{infile}" --outfile="{outfile}" --calc="{expression}"'
    cmd = [basic_cmd + cmd_args]
    logger.debug(f"cmd: {cmd}")
    func.run_cmd(cmd, shell=True)


def gdalinfo(infile):
    res = func.run_cmd(f"gdalinfo {infile}", shell=True)
    logger.info(res)


