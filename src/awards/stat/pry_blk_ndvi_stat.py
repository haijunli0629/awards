#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2023/11/10 13:21
#
#
import itertools
import logging

# import __init__ to add py scripts root dir into system path
# import custom lib
import pandas as pd

from awards.common import gdal_func
from awards.util import file_util

logger = logging.getLogger(__name__)

# map_dir = f"/gpfs/glad1/Haijun/data/paraguay/SAM_SOYCORN2023/Paraguay_Soy_Maps.tif.30m"
# ndvi_dir = f"/gpfs/glad1/Haijun/data/HLS.out/C30.med.deg.fill.blk/paraguay"

map_dir = "Z:/data/paraguay/SAM_SOYCORN2023/Paraguay_Soy_Maps.tif.30m"
ndvi_dir = "Z:/data/HLS.out/C30.med.deg.fill.blk/paraguay"

# map_dir = f"Z:/data/paraguay/SAM_SOYCORN2023/Paraguay_2ndSoy_Maps.tif.30m"
# ndvi_dir = f"Z:/data/HLS.out/C30.med.deg.fill.blk/paraguay"

# map_dir = f"Z:/data/paraguay/SAM_SOYCORN2023/Paraguay_Corn_Maps.tif.30m"
# ndvi_dir = f"Z:/data/HLS.out/C30.med.deg.fill.blk/paraguay"

blks = ['NO_01', 'NO_02', 'NO_03', 'NO_04', 'NO_05',
        'OT_01', 'OT_02', 'OT_03', 'OT_04', 'OT_05', 'OT_06', 'OT_07', 'OT_08', 'OT_09', 'OT_10',
        'SC_01', 'SC_02', 'SC_03', 'SC_04', 'SC_05', 'SC_06', 'SC_07', 'SC_08', 'SC_09', 'SC_10',
        'SC_11', 'SC_12', 'SC_13', 'SC_14', 'SC_15', 'SC_16', 'SC_17', 'SC_18', 'SC_19', 'SC_20']

blks = ['NO_01',
        'OT_01',
        'SC_01']


def main():
    # year = 2022
    years = [2022, 2023]
    df_tgts = []
    for blk in blks:
        blk_map = f"{map_dir}/{blk}_map.tif"
        if not file_util.exists(blk_map):
            logger.warning(f"blk map not exist: {blk}, skipping")
            continue

        all_ndvis = []
        for year in years:
            blk_ndvi_dir = f"{ndvi_dir}/{year}/{blk}/CF_1_Week"
            ndvis = file_util.list_files(root=blk_ndvi_dir, suffix="NDVI.tif", recursive=False)
            all_ndvis.append(ndvis)
        all_ndvis = list(itertools.chain.from_iterable(all_ndvis))
        all_ndvis = sorted(all_ndvis)
        logger.debug(all_ndvis)

        df = pd.DataFrame()
        df['map'] = gdal_func.readFile2Arr1d(blk_map)
        for ndvi in all_ndvis:
            filename = file_util.get_filename_in_path(ndvi)
            # Z:/data/HLS.out/C30.med.deg.fill.blk/paraguay/2022/OT_01/CF_1_Week\\HLS.C30.OT_01.CF_1_Week.2022.04.NDVI.tif
            parts = filename.split('.')
            col = f"{parts[4]}.{parts[5]}"
            df[col] = gdal_func.readFile2Arr1d(ndvi)
        df_tgt = df[df['map'] == 1]
        df_tgt.insert(0, 'blk', blk)
        df_tgts.append(df_tgt)
    df_res = pd.concat(df_tgts)
    df_res.head(10)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
