#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
import logging
import math

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import Satellite
from awards.common.img import LinearGapFillImgSpace
from awards.composite.core.strategy import FREQUENCY_DICT, Composite
from awards.postprocess.core.mpi import _mpi_linear_gap_fill
from awards.util import file_util, mpi_util
from awards.util.rs_file_util import CompImgUtil, DegCompImgUtil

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

    if not file_util.exists(indir):
        raise ValueError(f"indir not exist: {indir}")

    file_util.mkdir(outdir)

    deg_img_util = DegCompImgUtil(sat)
    # -------------- 1. build image space, read all val/doy/idx images at once into memory
    intervals = []
    val_imgs = []
    doy_imgs = []
    idx_imgs = []
    is_done = False
    gap_fill_intv = comp_rule.gap_fill_interval
    if nth_of_frequencies is None or len(nth_of_frequencies) == 0:
        min_nth_candidate = 1
        max_nth_candidate = comp_cnt
    else:
        min_nth_candidate = min(nth_of_frequencies) - gap_fill_intv
        max_nth_candidate = max(nth_of_frequencies) + gap_fill_intv

    for i in range(1, comp_cnt + 1):
        if i < min_nth_candidate or i > max_nth_candidate:
            logger.warning(f"min_nth_candidate: {min_nth_candidate}, max_nth_candidate: {max_nth_candidate}, "
                           f"skip current: {i}")
            continue

        suffix = f"{comp_freq.name}.{resolution}.{year}.{i:02d}.{band_name}.tif"
        bandfiles = file_util.list_files(indir, suffix, recursive=False)
        if len(bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir, i, comp_cnt, band_name))
            continue
        sample_file = bandfiles[0]
        tile = deg_img_util.parse_tile(sample_file)
        basename = f"{sat.name}.{tile}"
        # current image to be interpolated, get all images as potential candidates
        cur_img, cur_meta_idx_img, cur_meta_doy_img, cur_meta_granule = CompImgUtil._gen_related_filepaths(
            indir, basename, suffix, with_individual_meta)
        intervals.append(i)
        val_imgs.append(cur_img)
        doy_imgs.append(cur_meta_doy_img)
        idx_imgs.append(cur_meta_idx_img)

    if len(val_imgs) == 0:
        if is_done:
            logger.warning("all gap-filing should have done, exit")
            return
        else:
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
        # current image to be interpolated or copied on boundary intervals
        suffix = f"{comp_freq.name}.{resolution}.{year}.{i:02d}.{band_name}.tif"
        bandfiles = file_util.list_files(indir, suffix, recursive=False)
        if len(bandfiles) == 0:
            logger.warning("no band files matched by %s indir (%s), %s/%s, band: %s, skip." %
                           (composite, indir, i, comp_cnt, band_name))
            continue
        sample_file = bandfiles[0]
        tile = deg_img_util.parse_tile(sample_file)
        basename = f"{sat.name}.{tile}"
        outfile, out_meta_idx, out_meta_doy, meta_granule = CompImgUtil._gen_related_filepaths(
            outdir, basename, suffix, with_individual_meta)

        # copy meta granule if source file exist
        granule_filename = file_util.get_filename_in_path(meta_granule)
        in_granule = f"{indir}/{granule_filename}"
        if file_util.exists(in_granule) and (with_overwrite or not file_util.exists(meta_granule)):
            if rank == ROOT:
                file_util.cp(in_granule, meta_granule, with_overwrite=with_overwrite)

        if not with_overwrite:
            if file_util.exists(outfile) and file_util.exists(out_meta_idx) and file_util.exists(out_meta_doy):
                logger.warning(f"all outputs exist, skip. outfile: {outfile}")
                continue

        max_interval = img_space.max_valid_interval
        min_interval = img_space.min_valid_interval
        if i == 1 or i == comp_cnt or not (min_interval < i < max_interval):
            # Preserve boundary intervals by copying source composite + metadata directly instead of dropping them
            if rank == ROOT:
                in_img, in_meta_idx, in_meta_doy, _ = CompImgUtil._gen_related_filepaths(
                    indir, basename, suffix, with_individual_meta)
                logger.info(f"boundary interval {i} (valid range {min_interval}..{max_interval}): copying source files to {outdir}")
                if file_util.exists(in_img):
                    file_util.cp(in_img, outfile, with_overwrite=with_overwrite)
                if file_util.exists(in_meta_idx):
                    file_util.cp(in_meta_idx, out_meta_idx, with_overwrite=with_overwrite)
                if file_util.exists(in_meta_doy):
                    file_util.cp(in_meta_doy, out_meta_doy, with_overwrite=with_overwrite)
            continue

        cur_img = "%s/%s" % (indir, file_util.get_filename_in_path(outfile))
        logger.info("%s/%s: cur_img: %s" % (i, comp_cnt, cur_img))
        _mpi_linear_gap_fill.do(img_space, i, df_dict,
                                outfile, batch_size_in_height, batch_size_in_width,
                                out_meta_idx, out_meta_doy, with_overwrite)


def do(indir, resolution, band_list, year, nodata_list, frequency, outdir, nth_of_frequencies,
       batch_size_in_height, batch_size_in_width,
       with_overwrite=False, with_individual_meta=False):
    comp_freq = FREQUENCY_DICT.get(frequency)
    if comp_freq is None:
        raise ValueError("unsupported frequency: %s \n %s" % (frequency, const.COMPOSITE_FREQUENCY_USAGE))

    composite = Composite(comp_freq, invalid_data=nodata_list)

    for band in band_list:
        process_single_band(Satellite.S2, indir, resolution, band, year, composite, outdir, nth_of_frequencies,
                            batch_size_in_height, batch_size_in_width, with_overwrite, with_individual_meta)

