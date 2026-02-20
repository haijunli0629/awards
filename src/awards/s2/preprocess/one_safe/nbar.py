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

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.brdf import mpi_brdf_correct
from awards.common import const
from awards.common.const import R10M, Satellite
from awards.rios_imp import rios_brdf
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)
comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
ROOT = 0


def do(safe_dir, with_mpi=False, batch_size_in_height=None, batch_size_in_width=None, with_overwrite=False):
    """
    For NBAR calculateion, MPI model is recommended since the c-factor involves 2d interpolation
    for 10m resolution, it is time-consuming without MPI support
    """
    logger.info("process safe_dir: %s" % safe_dir)

    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_SR, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("sr already deleted, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    flags = file_util.list_files(safe_dir, const.SUFFIX_DELETE_ANGLE, recursive=False)
    if len(flags) > 0:
        flagfile = flags[-1]
        logger.warning("angle already deleted, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
        return

    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_NBAR_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_outdir, suffix=f"_SR_B02_{R10M}.tif")

    # ----------- 3. BRDF correction to get NBAR
    # T50UQV_20190729T025549_SAA_10m.tif
    saa = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.ANGLE_SAA, R10M)
    sza = "{0}/{1}_{2}_{3}.tif".format(r10m_outdir, prefix, const.ANGLE_SZA, R10M)
    band_list = const.S2_SR_LIST
    for band in band_list:
        infile = "{0}/{1}_SR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        outfile = "{0}/{1}_NBAR_{2}_{3}.tif".format(r10m_outdir, prefix, band, R10M)
        if rank == ROOT:
            logger.info(f"rank {rank}/{rank_size}, calculate NBAR, band: {band}, infile: {infile}")
        # T50UQV_20190729T025549_VAA_B02_10m.tif
        vaa = "{0}/{1}_{2}_{3}_{4}.tif".format(r10m_outdir, prefix, const.ANGLE_VAA, band, R10M)
        vza = "{0}/{1}_{2}_{3}_{4}.tif".format(r10m_outdir, prefix, const.ANGLE_VZA, band, R10M)
        if with_mpi:
            mpi_brdf_correct.do(sat=Satellite.S2, infile=infile, band=band, sza_file=sza, saa_file=saa, vza_file=vza, vaa_file=vaa, outfile=outfile,
                                batch_size_in_height=batch_size_in_height,
                                batch_size_in_width=batch_size_in_width,
                                with_overwrite=with_overwrite)
        else:
            # initial implementation
            # brdf_correct.do(infile, band, sza_file=sza, saa_file=saa, vza_file=vza, vaa_file=vaa,
            #                 outfile=outfile, with_overwrite=with_overwrite)
            # rios implementation with block reading/writing, 3 minutes for a 10m band
            rios_brdf.nbar(infile, band, sza_file=sza, saa_file=saa, vza_file=vza, vaa_file=vaa, outfile=outfile,
                           nodata=const.Zero, x_window_size=512, y_window_size=512)
    if rank == ROOT:
        flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_NBAR_SUCCESS)
        logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for NBAR output")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir of SAFE directory")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    with_overwrite = args.with_overwrite

    do(indir, with_mpi=True, batch_size_in_width=1000, batch_size_in_height=1000, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe nbar starting...")
        main()
        logger.info("one_safe nbar done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
