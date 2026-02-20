#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import itertools
import logging

import numpy as np
import pandas as pd
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.postprocess.core import deg_tiling_band
from awards.util import file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0


def do(base_indir, base_outdir,
       deg_tile: str,
       deg_tile_shp,
       utm_tiles,
       band_list,
       composite_rule="1m.10m",
       with_overwrite=False):
    deg_tile = deg_tile.upper()
    all_files = []
    suffix_list = []
    # find all candidate for all bands
    for band in band_list:
        cur_files = []
        for tile in utm_tiles:
            indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
            if not file_util.exists(indir):
                logger.warning("indir (%s) not exists, the tile (%s) might not be downloaded, skip." % (indir, tile))
                continue
            # list files by band name, containing time-series images
            # 51TYN.CF_1_Month.10m.2019.04.B02.tif
            band_suffix = "%s.tif" % band
            files = file_util.list_files(indir, band_suffix, recursive=False)
            if len(files) == 0:
                logger.warning("no files found for deg_tile (%s) by band suffix (%s) in dir (%s), skip." %
                               (deg_tile, band_suffix, indir))
                continue

            all_files.append(files)  # all bands
            cur_files.append(files)  # current band

        cur_band_files = list(itertools.chain.from_iterable(cur_files))
        if len(cur_band_files) == 0:
            logger.error("no candidate files found for tile (%s) and band (%s), return..." % (deg_tile, band))
            return False

    all_band_files = list(itertools.chain.from_iterable(all_files))
    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        suffix = filename.split('.')[1:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix_list.append(".".join(suffix))

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_band_files
    # group by suffix
    files_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    outdir = "%s/%s/%s" % (base_outdir, deg_tile, composite_rule)
    file_util.mkdir(outdir)

    # split tasks in MPI based on bands
    total_cnt = len(files_dict)  # number of batches
    dict_keys = list(files_dict.keys())
    arr_dict_keys_cur = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, np.asarray(dict_keys))

    cur_dict = {}
    for key in arr_dict_keys_cur:
        cur_dict[key] = files_dict[key]

    # process current dict items
    success = True
    for key, value in cur_dict.items():
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        suffix = key
        files = value
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        logger.info("all files cnt for tile (%s) and suffix (%s): %s" % (deg_tile, suffix, len(files)))
        success &= deg_tiling_band.do_tiling(files, deg_tile_shp, outfile,
                                             with_average_fn=True, with_overwrite=with_overwrite)
        logger.info("done, tile (%s) and suffix (%s)" % (deg_tile, suffix))

    return success
