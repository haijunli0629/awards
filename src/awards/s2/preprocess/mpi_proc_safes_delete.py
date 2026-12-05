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
import os
import sys
from datetime import datetime

import numpy as np
from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.common.const import R10M, R20M
from awards.util import file_util, mpi_util
from awards.util.rs_file_util import S2MetaUtil, S2SafeDirUtil

logger = logging.getLogger(__name__)

# comm = MPI.COMM_WORLD
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))


def _rm_harm_jp2(safe_dir):
    logger.info(f"_rm_harm_jp2: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_JP2_HARM, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")

    for band in const.S2_SR_LIST_10m:
        logger.debug("r10m, %s..." % band)
        basename = "%s_%s_%s" % (prefix, band, R10M)
        harmonized_jp2 = "{0}/{1}.{2}.jp2".format(r10m_indir, basename, const.STR_HARMONIZED)
        file_util.rmdir(harmonized_jp2)

    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    for band in const.S2_SR_LIST_20m:
        logger.debug("r20m, %s..." % band)
        basename = "%s_%s_%s" % (prefix, band, R20M)
        harmonized_jp2 = "{0}/{1}.{2}.jp2".format(r20m_indir, basename, const.STR_HARMONIZED)
        file_util.rmdir(harmonized_jp2)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_JP2_HARM)
    logger.info("process done: %s" % flag_file)


def _rm_jp2(safe_dir):
    logger.info(f"_rm_ini_jp2: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_JP2, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    jp2_files = file_util.list_files(r10m_indir, ".jp2", recursive=False)
    for jp2 in jp2_files:
        file_util.rmdir(jp2)

    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    jp2_files = file_util.list_files(r20m_indir, ".jp2", recursive=False)
    for jp2 in jp2_files:
        file_util.rmdir(jp2)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_JP2)
    logger.info("process done: %s" % flag_file)


def _rm_angle(safe_dir):
    logger.info(f"_rm_angle: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_ANGLE, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    xml = "{0}/GRANULE/{1}/MTD_TL.xml".format(safe_dir, subdir)
    r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
    tile_prefix = S2MetaUtil.get_simple_tile_base(xml)
    outfile_sza = "%s/%s_%s_%s.tif" % (r10m_outdir, tile_prefix, const.ANGLE_SZA, R10M)
    outfile_saa = "%s/%s_%s_%s.tif" % (r10m_outdir, tile_prefix, const.ANGLE_SAA, R10M)
    file_util.rmdir(outfile_sza)
    file_util.rmdir(outfile_saa)

    resolution = R10M
    outdir = r10m_outdir

    for band_id, band_name in const.S2_BANDS_ORDER.items():
        outfile_vza = "%s/%s_%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VZA, band_name, resolution)
        outfile_vaa = "%s/%s_%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VAA, band_name, resolution)
        file_util.rmdir(outfile_vza)
        file_util.rmdir(outfile_vaa)

    outfile_vza_mean = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VZA_MEAN, resolution)
    outfile_vaa_mean = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VAA_MEAN, resolution)
    file_util.rmdir(outfile_vza_mean)
    file_util.rmdir(outfile_vaa_mean)

    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")
    outfile = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLES, R10M)
    file_util.rmdir(outfile)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_ANGLE)
    logger.info("process done: %s" % flag_file)


def _rm_r20m_out(safe_dir):
    logger.info(f"_rm_r20m_out: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_R20M_OUT, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r20m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R20M)
    r20m_outdir = "{0}/out".format(r20m_indir)
    file_util.rmdir(r20m_outdir)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_R20M_OUT)
    logger.info("process done: %s" % flag_file)


def _rm_nbar_msked(safe_dir):
    logger.info(f"_rm_nbar_msked: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_NBAR_MSKED, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_NBAR_B02_Masked_{R10M}.tif")
    for band in const.S2_NBAR_BAND_LIST:
        infile = "{0}/{1}_{2}_Masked_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        file_util.rmdir(infile)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_NBAR_MSKED)
    logger.info("process done: %s" % flag_file)


def _rm_nbar(safe_dir):
    logger.info(f"_rm_nbar: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_NBAR, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_NBAR_B02_{R10M}.tif")
    for band in const.S2_NBAR_BAND_LIST:
        infile = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        file_util.rmdir(infile)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_NBAR)
    logger.info("process done: %s" % flag_file)


def _rm_sr(safe_dir):
    logger.info(f"_rm_sr: {safe_dir}")
    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_SR, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    r10m_outdir = "{0}/out".format(r10m_indir)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")

    for band in const.S2_SR_LIST_10m:
        outfile = "{0}/{1}_SR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)  # r10m tif
        file_util.rmdir(outfile)

    for band in const.S2_SR_LIST_20m:
        outfile = "{0}/{1}_SR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)  # r10m tif
        file_util.rmdir(outfile)

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DELETE_SR)
    logger.info("process done: %s" % flag_file)


def delete_for_one_safe(safe_dir):
    _rm_angle(safe_dir)
    _rm_r20m_out(safe_dir)
    _rm_sr(safe_dir)
    _rm_nbar(safe_dir)
    _rm_harm_jp2(safe_dir)
    # _rm_jp2(safe_dir)


def run_batch(dirs, with_overwrite=False):
    cnt = len(dirs)
    i = 0
    for safe_dir in dirs:
        i += 1
        logger.info("rank: %s, %s/%s, %s, with_overwrite: %s" % (rank, i, cnt, safe_dir, with_overwrite))
        try:
            delete_for_one_safe(safe_dir)
        except Exception as exp:
            logger.exception(f"exception for safe_dir: {safe_dir}, exp: {exp}")
            # contuinue processing, the error information should be retrieved after all SAFEs are done
            # raise exp


def do_parallel(indir, pattern, with_overwrite=False):
    dirs = file_util.list_dirs(indir, suffix=".SAFE", recursive=False)
    tgt_dirs = []
    if pattern is not None:
        for adir in dirs:
            if pattern in adir:
                tgt_dirs.append(adir)
    else:
        tgt_dirs = dirs

    total_cnt = len(tgt_dirs)  # number of batches
    if total_cnt == 0:
        logger.warning(f"no SAFE dirs matched pattern ({pattern}) in indir ({indir}), skip.")
        return
    batch_idx_in_rank = mpi_util.cal_batch_idx_in_rank(total_cnt, rank_size, rank, with_round_robin=True)
    cur_dirs = np.array(tgt_dirs)[batch_idx_in_rank]
    run_batch(cur_dirs, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="process for SAFE list in r20m and r10m")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dirs of SAFE directory")
    parser.add_argument("-p",
                        "--pattern",
                        help="target pattern of SAFE directory")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    pattern = args.pattern
    do_parallel(indir, pattern)


if __name__ == '__main__':
    try:
        logger.info("mpi_proc_safes_delete starting...")
        begin_time = datetime.now()
        main()
        logger.info("mpi_proc_safes_delete all done, running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
    except Exception as e:
        logger.exception(e)
        logger.error(f"{rank}/{rank_size}, abort...")
        comm.Abort(1)
        exit(-1)
