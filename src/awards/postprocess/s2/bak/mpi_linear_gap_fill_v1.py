#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import logging
import math
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import LinearGapFillImgSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite
from awards.postprocess.core.mpi import _mpi_linear_gap_fill
from awards.util import args_util, file_util, mpi_util

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def process_single_band(sat: Satellite, indir, resolution, band_name,
                        year,
                        composite: Composite,
                        outdir,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False):
    comp_freq = composite.freq
    comp_cnt = composite.rule.cnt
    comp_rule = composite.rule
    gap_fill_interval = comp_rule.gap_fill_interval

    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num > comp_cnt:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "when using composite rule [%s]" % (num, nth_of_frequencies, comp_cnt, composite.rule))

    for i in range(1, comp_cnt + 1):
        if nth_of_frequencies is not None and i not in nth_of_frequencies:
            logger.warning("only interpolation for nth_of_frequencies: %s, skip current: %s" % (nth_of_frequencies, i))
            continue
        if i == 1 or i == comp_cnt:
            logger.warning("can not apply linear interpolation to the fist/last composite image, skipping")
            continue

        cur_img_name = "%s.%s.%s.%02d.%s.tif" % (comp_freq.name, resolution, year, i, band_name)
        bandfiles = file_util.list_files(indir, cur_img_name, recursive=False)
        if len(bandfiles) == 0:
            logger.warning("no band files matched by %s, %s/%s, band: %s, skipping..." %
                           (composite, i, comp_cnt, band_name))
            continue

        sample_file = bandfiles[0]
        tile = file_util.get_filename_in_path(sample_file).split(".")[0]
        prefix_with_year = f"{tile}.{comp_freq.name}.{resolution}.{year}"

        cur_img = "%s/%s.%s.%s.%s.%02d.%s.tif" % (indir, tile, comp_freq.name, resolution, year, i, band_name)
        if not file_util.exists(cur_img):
            logger.warning("%s/%s: current file not exists: %s, skipping..." % (i, comp_cnt, cur_img))
            continue

        outfile = "%s/%s" % (outdir, file_util.get_filename_in_path(cur_img))
        out_meta_idx = f"{outdir}/{prefix_with_year}.{i:02d}.{const.STR_META_IDX}.tif"
        out_meta_doy = f"{outdir}/{prefix_with_year}.{i:02d}.{const.STR_META_DOY}.tif"
        if not with_overwrite:
            if file_util.exists(outfile) and file_util.exists(out_meta_idx) and file_util.exists(out_meta_doy):
                logger.warning(f"all outputs exist, skip. outfile: {outfile}")
                continue

        logger.info(f"find candidates files and build ImgSpace for current interval: {i}")
        # -------------- 1. build image space, read all required val/doy/idx images at once into memory
        intervals = []
        val_imgs = []
        doy_imgs = []
        idx_imgs = []
        for j in range(i - gap_fill_interval, i + gap_fill_interval + 1):
            if not (1 <= j <= comp_cnt):
                continue
            cur_img = f"{indir}/{prefix_with_year}.{j:02d}.{band_name}.tif"
            cur_meta_idx_img = f"{indir}/{prefix_with_year}.{j:02d}.{const.STR_META_IDX}.tif"
            cur_meta_doy_img = f"{indir}/{prefix_with_year}.{j:02d}.{const.STR_META_DOY}.tif"
            if not file_util.exists(cur_img) or \
                    not file_util.exists(cur_meta_idx_img) or \
                    not file_util.exists(cur_meta_doy_img):
                logger.error("%s/%s: one of current candidate files does not exists, skip. cur_img: %s, "
                             "cur_meta_idx: %s, cur_meta_doy: %s" %
                             (j, comp_cnt, cur_img, cur_meta_idx_img, cur_meta_doy_img))
                continue
            intervals.append(j)
            val_imgs.append(cur_img)
            doy_imgs.append(cur_meta_doy_img)
            idx_imgs.append(cur_meta_idx_img)
        if len(val_imgs) == 0:
            raise ValueError(f"no candidate files found for interval ({i}) for band ({band_name}) in dir ({indir})")
        img_space = LinearGapFillImgSpace(sat, comp_rule, intervals, val_imgs, doy_imgs, idx_imgs)

        # -------------- 2. read data in root rank, send to other ranks
        info = img_space.info
        if batch_size_in_height is None:
            batch_size_in_height = info.height
        if batch_size_in_width is None:
            batch_size_in_width = info.width
        # ==================== cal se in all ranks in batch_size_in_height and batch_size_in_width
        n_batch_height = math.ceil(info.height / batch_size_in_height)
        n_batch_width = math.ceil(info.width / batch_size_in_width)  # number of batches
        n_batch = n_batch_height * n_batch_width  # number of batches
        df_dict = mpi_util.send_recv_img_space_x_arr(img_space, info.width, info.height,
                                                     batch_size_in_height, batch_size_in_width,
                                                     n_batch, n_batch_height, n_batch_width, rank_size,
                                                     check_dtype=False, tag_str="gap_fill_v1")

        _mpi_linear_gap_fill.do(img_space, i, df_dict,
                                outfile, batch_size_in_height, batch_size_in_width,
                                out_meta_idx, out_meta_doy, with_overwrite)


def do(indir, resolution, band_list, year, nodata, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width, with_overwrite=False):
    comp_freq = FREQUENCY_DICT[frequency]
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % frequency, const.COMPOSITE_FREQUENCY_USAGE)

    composite = Composite(comp_freq, invalid_data=[nodata])

    for band in band_list:
        process_single_band(Satellite.S2, indir, resolution, band, year, composite, outdir, nth_of_frequencies,
                            batch_size_in_height, batch_size_in_width, with_overwrite)


def add_args_parser():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation in MPI")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument('-y',
                        '--year',
                        help="target year to process",
                        required=True)
    parser.add_argument('-nd',
                        '--nodata',
                        nargs='+',
                        type=int,
                        help='nodata',
                        required=False)
    parser.add_argument('-f',
                        '--frequency',
                        help=const.COMPOSITE_FREQUENCY_USAGE,
                        required=True)
    parser.add_argument('-n',
                        '--nth_of_frequencies',
                        nargs='+',
                        type=int,
                        help="the nth list of frequency to composite, if not provided, we'll composite for all "
                             "intervals calculated from frequency",
                        required=False)
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output directory")
    parser.add_argument("-s",
                        "--batch_size_in_height",
                        type=int,
                        required=False,
                        help="batch size in image height")
    parser.add_argument("-sw",
                        "--batch_size_in_width",
                        type=int,
                        required=False,
                        help="batch size in image width, a MPI process for each batch")
    args_util.add_arg_for_overwrite(parser)
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    band_list = args.band_list
    nodata = args.nodata
    year = args.year
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_nbar = args.with_nbar

    file_util.mkdir(outdir)

    if nodata is None:
        nodata = 0
    band_list = args_util.determine_s2_band_list(band_list, with_nbar)
    do(indir, resolution, band_list, year, nodata, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width, with_overwrite)


if __name__ == '__main__':
    """ gap fill by linear interpolation """
    try:
        begin_time = datetime.now()
        logger.info("mpi_linear_gap_fill_v1 starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_linear_gap_fill_v1 done, running_time: %s" % running_time)

        import sys

        sys.exit()
    except Exception as e:
        logger.exception(e)
        exit(-1)
