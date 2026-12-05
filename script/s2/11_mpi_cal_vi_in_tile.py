#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import logging
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const, yml_logging
from awards.common.img import S2BandImgSpace
from awards.composite.core.strategy import Composite
from awards.util import args_util, comp_util, file_util, mpi_util
from awards.vi import vi_common

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def run_batch(base_indir, base_outdir, tile, subdir_rule,
              resolution, composite: Composite,
              year, nth_of_frequencies, vi_list,
              with_overwrite=False,
              with_nbar=False):
    comp_name = composite.rule.name
    comp_range = comp_util.get_composite_range(composite, nth_of_frequencies)

    tile_dir = "%s/%s/%s" % (base_indir, tile, subdir_rule)
    tile_outdir = "%s/%s/%s" % (base_outdir, tile, subdir_rule)
    file_util.mkdir(tile_outdir)
    # S2.N51E121.CF_1_Month.10m.2019.04.B02.tif
    # S2.N51E121.CF_1_Month.10m.2019
    # s = "S2.N28W098.CF_10_Day.10m.2019.21.NBAR_B02.tif"
    basename = "S2.%s.%s.%s.%s" % (tile, comp_name, resolution, year)

    # split tasks in MPI
    arr_comp_range = np.asarray(comp_range)
    total_cnt = len(arr_comp_range)  # number of batches
    arr_cur_comp_range = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, arr_comp_range)
    logger.info("rank: %s, arr_comp_range: %s, arr_cur_comp_range: %s" % (rank, arr_comp_range, arr_cur_comp_range))

    success = True
    cur_cnt = len(arr_cur_comp_range)
    i = 0
    for nth in arr_cur_comp_range:
        i += 1
        # N51E121.CF_1_Month.10m.2019.04.B02.tif
        # 17TQF.CF_1_Month.10m.2019.06.NBAR_B12.tif
        if with_nbar:
            prefix = "%s.%02d.%s" % (basename, nth, const.NBAR_PREFIX)
        else:
            prefix = "%s.%02d." % (basename, nth)
        logger.info("rank: %s, %s/%s in arr_cur_comp_range, prefix: %s" % (rank, i, cur_cnt, prefix))
        blue = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_BLUE)
        green = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_GREEN)
        red = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_RED)
        re1 = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_RED_EDGE_1)
        re2 = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_RED_EDGE_2)
        re3 = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_RED_EDGE_3)
        nir = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_NIR)
        swir1 = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_SWIR1)
        swir2 = "%s/%s%s.tif" % (tile_dir, prefix, const.S2_SWIR2)
        s2img = S2BandImgSpace(blue=blue, green=green, red=red, re1=re1, re2=re2, re3=re3, nir=nir,
                               swir1=swir1, swir2=swir2)
        success &= vi_common.cal_vi(s2img, vi_list, tile_outdir,
                                    outfile_prefix=prefix, with_overwrite=with_overwrite)

    # gathers data in root rank, send data as a tuple
    # send_obj = (rank, success)
    # mpi_util.gather_and_touch(send_obj, ROOT, tile_outdir, const.SUFFIX_VI_SUCCESS)


def do_parallel(base_indir, base_outdir, tile, resolution, year, frequency,
                nth_of_frequencies, vi_list, with_overwrite, with_nbar):
    comp_freq = comp_util.get_composite_frequency_by_str(frequency)
    composite = Composite(comp_freq)
    subdir_rule = "%s.%s" % (frequency, resolution)
    run_batch(base_indir, base_outdir, tile, subdir_rule, resolution, composite, year,
              nth_of_frequencies, vi_list, with_overwrite, with_nbar)


def add_parser():
    parser = argparse.ArgumentParser(description="MPI - cal VI in degree tiles")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for degree tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-t",
                        "--tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-y',
                        '--year',
                        type=int,
                        default=2019,
                        help="year of composite, default is 2019",
                        required=False)
    parser.add_argument('-n',
                        '--nth_of_frequencies',
                        nargs='+',
                        type=int,
                        help="the nth list of frequency to composite, if not provided, we'll composite for all "
                             "intervals calculated from frequency",
                        required=False)
    args_util.add_arg_for_overwrite(parser)
    parser.add_argument('-vi',
                        '--vi_list',
                        nargs='+',
                        type=str,
                        help='vi_list, for example: NDVI NDWI',
                        required=False)
    args_util.add_arg_for_with_nbar(parser)
    return parser


def main():
    parser = add_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    tile = args.tile
    resolution = args.resolution
    frequency = args.frequency
    year = args.year
    nth_of_frequencies = args.nth_of_frequencies
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar
    vi_list = args.vi_list

    if vi_list is None:
        vi_list = const.VI_BAND_LIST
    else:
        for vi in vi_list:
            if vi not in const.ALL_VI_BAND_LIST:
                raise ValueError("unknown VI: %s, supported band list: %s" % (vi, const.ALL_VI_BAND_LIST))
        logger.warning("only cal for VIs: %s" % vi_list)

    do_parallel(indir, outdir, tile, resolution, year, frequency,
                nth_of_frequencies, vi_list, with_overwrite, with_nbar)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("starting...")
        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("done, running_time: %s" % running_time)
    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
