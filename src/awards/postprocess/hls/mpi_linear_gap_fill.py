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
import sys
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import LinearGapFillImgSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite
from awards.postprocess.core.mpi import _mpi_linear_gap_fill
from awards.util import args_util, file_util, mpi_util
from awards.util.rs_file_util import CompImgUtil, DegCompImgUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def process_single_band(sat: Satellite, indir, band_name, year,
                        composite: Composite,
                        outdir,
                        nth_of_frequencies,
                        batch_size_in_height,
                        batch_size_in_width,
                        with_overwrite=False,
                        with_individual_meta=False):
    comp_freq = composite.freq
    comp_rule = composite.rule
    comp_cnt = comp_rule.cnt
    if nth_of_frequencies is not None:
        for num in nth_of_frequencies:
            if num <= 0 or num > comp_cnt:
                raise ValueError("the number [%s] in nth_of_frequencies [%s] should be less than composite_cnt [%s] "
                                 "and greater than 0 when using composite rule [%s]" %
                                 (num, nth_of_frequencies, comp_cnt, composite.rule))

    deg_img_util = DegCompImgUtil(sat)
    # -------------- 1. build image space, read all val/doy/idx images at once into memory
    intervals = []
    val_imgs = []
    doy_imgs = []
    idx_imgs = []
    tile = None
    for i in range(1, comp_cnt + 1):
        suffix = f"{comp_freq.name}.{year}.{i:02d}.{band_name}.tif"
        bandfiles = file_util.list_files(indir, suffix, recursive=False)
        if len(bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir, i, comp_cnt, band_name))
            continue
        sample_file = bandfiles[0]
        tile = deg_img_util.parse_tile(sample_file)
        basename = f"{sat.name}.{const.HLS_C30}.{tile}"
        # get all images as potential candidates
        cur_img, cur_meta_idx_img, cur_meta_doy_img, meta_granule = CompImgUtil._gen_related_filepaths(
            indir, basename, suffix, with_individual_meta)
        intervals.append(i)
        val_imgs.append(cur_img)
        doy_imgs.append(cur_meta_doy_img)
        idx_imgs.append(cur_meta_idx_img)
    if len(val_imgs) == 0:
        raise ValueError(f"no files found for intervals for band ({band_name}) in dir ({indir})")
    img_space = LinearGapFillImgSpace(sat, comp_rule, intervals, val_imgs, doy_imgs, idx_imgs, comp=composite)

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
    # read data in root rank and send to other ranks
    df_dict = mpi_util.send_recv_img_space_x_arr(img_space, info.width, info.height,
                                                 batch_size_in_height, batch_size_in_width,
                                                 n_batch, n_batch_height, n_batch_width, rank_size,
                                                 check_dtype=False, tag_str="gap_fill")

    # -------------- 3. interpolate for all intervals
    for i in range(1, comp_cnt + 1):
        if nth_of_frequencies is not None and i not in nth_of_frequencies:
            logger.debug("only interpolation for nth_of_frequencies: %s, skip current: %s" % (nth_of_frequencies, i))
            continue
        if i not in intervals:
            continue

        basename = f"{sat.name}.{const.HLS_C30}.{tile}"
        suffix = f"{comp_freq.name}.{year}.{i:02d}.{band_name}.tif"
        outfile, out_meta_idx, out_meta_doy, out_meta_granule = CompImgUtil._gen_related_filepaths(
            outdir, basename, suffix, with_individual_meta)
        if not with_overwrite:
            if file_util.exists(outfile) and file_util.exists(out_meta_idx) and file_util.exists(out_meta_doy):
                logger.warning(f"all outputs exist, skip. outfile: {outfile}")
                continue

        max_interval = img_space.max_valid_interval
        min_interval = img_space.min_valid_interval
        if i == 1 or i == comp_cnt or not (min_interval < i < max_interval):
            if rank == ROOT:
                in_img, in_meta_idx, in_meta_doy, in_meta_granule = CompImgUtil._gen_related_filepaths(
                    indir, basename, suffix, with_individual_meta)
                logger.info(f"boundary interval {i} (valid range {min_interval}..{max_interval}): copying source files to {outdir}")
                for src, dst in (
                    (in_img, outfile),
                    (in_meta_idx, out_meta_idx),
                    (in_meta_doy, out_meta_doy),
                    (in_meta_granule, out_meta_granule),
                ):
                    if file_util.exists(src):
                        file_util.cp(src, dst, with_overwrite=with_overwrite)
            continue

        cur_img = outfile.replace(outdir, indir)
        logger.info("%s/%s: cur_img: %s" % (i, comp_cnt, cur_img))
        _mpi_linear_gap_fill.do(img_space, i, df_dict,
                                outfile, batch_size_in_height, batch_size_in_width,
                                out_meta_idx, out_meta_doy, with_overwrite)


def do(indir, band_list, year, nodata, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width,
       with_overwrite=False, with_individual_meta=False):
    comp_freq = FREQUENCY_DICT.get(frequency)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (frequency, const.COMPOSITE_FREQUENCY_USAGE))

    if isinstance(nodata, (list, tuple)):
        invalid_data = [int(v) for v in nodata]
    elif nodata is not None:
        invalid_data = [int(nodata)]
    else:
        invalid_data = [const.HLS_NO_DATA]
    composite = Composite(comp_freq, invalid_data=invalid_data)

    for band in band_list:
        process_single_band(Satellite.HLS, indir, band, year, composite, outdir, nth_of_frequencies,
                            batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


def add_args_parser():
    parser = argparse.ArgumentParser(description="gap filling by linear interpolation")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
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
    args_util.add_arg_for_individual_meta(parser)
    args_util.add_arg_for_band_str_list(parser)
    return parser


def main():
    parser = add_args_parser()
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    band_str_list = args.band_str_list
    nodata = args.nodata
    year = args.year
    frequency = args.frequency
    outdir = args.outdir
    nth_of_frequencies = args.nth_of_frequencies
    batch_size_in_height = args.batch_size_in_height
    batch_size_in_width = args.batch_size_in_width
    with_overwrite = args.with_overwrite
    with_individual_meta = args.with_individual_meta

    logger.info(f"only interpolation for nth_of_frequencies: {nth_of_frequencies}")

    file_util.mkdir(outdir)
    if nodata is None:
        nodata = const.HLS_NO_DATA

    if band_str_list is None:
        band_str_list = const.HLS_SR_BAND_STR_LIST

    do(indir, band_str_list, year, nodata, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)


if __name__ == '__main__':
    """ gap fill by linear interpolation """
    try:
        begin_time = datetime.now()
        logger.info("mpi_linear_gap_fill starting...")

        main()

        end_time = datetime.now()
        running_time = end_time - begin_time
        logger.info("mpi_linear_gap_fill done, running_time: %s" % running_time)

    except Exception as e:
        logger.exception(e)
        comm.Abort(1)
