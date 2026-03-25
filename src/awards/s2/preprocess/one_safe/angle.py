#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import argparse
import logging
import os
import sys
from datetime import datetime

from awards.common import const, gdal_func
from awards.common.const import R10M
from awards.s2.brdf import solar_angle_band, view_angle_band
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(safe_dir, with_overwrite=False):
    logger.info("process safe_dir: %s" % safe_dir)
    if not with_overwrite:
        flags = file_util.list_files(safe_dir, const.SUFFIX_PROCESS_ANGLE_SUCCESS, recursive=False)
        if len(flags) > 0:
            flagfile = flags[-1]
            logger.warning("already processed, safe dir: %s, latest flag: %s, skip." % (safe_dir, flagfile))
            return

    subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
    r10m_indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, R10M)
    xml = "{0}/GRANULE/{1}/MTD_TL.xml".format(safe_dir, subdir)
    r10m_outdir = "{0}/GRANULE/{1}/IMG_DATA/R{2}/out".format(safe_dir, subdir, R10M)
    prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(r10m_indir, suffix=f"_AOT_{R10M}.jp2")

    # ----------- 1. generate solar/view angle bands
    logger.info("generate solar angle bands...")
    solar_angle_band.do(xml, r10m_outdir, with_overwrite=with_overwrite)

    logger.info("generate view angle bands...")
    view_angle_band.do(xml, r10m_outdir, with_overwrite=with_overwrite)

    # ----------- 2. layer stack for VZA/VZZ/SZA/SAA, generate angles_file for fmask
    vaa = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLE_VAA_MEAN, R10M)
    vza = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLE_VZA_MEAN, R10M)
    saa = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLE_SAA, R10M)
    sza = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLE_SZA, R10M)
    infiles = [vaa, vza, saa, sza]
    outfile = "%s/%s_%s_%s.tif" % (r10m_outdir, prefix, const.ANGLES, R10M)
    logger.info("generate angles file: %s" % outfile)
    # set band names for layer-staced file
    bands = [1, 2, 3, 4]
    band_names = [const.ANGLE_VAA_MEAN, const.ANGLE_VZA_MEAN, const.ANGLE_SAA, const.ANGLE_SZA]
    gdal_func.layerstack(infiles, outfile, with_overwrite=with_overwrite, bands_desc_dict=zip(bands, band_names))

    flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_PROCESS_ANGLE_SUCCESS)
    logger.info("process done: %s" % flag_file)


def main():
    parser = argparse.ArgumentParser(description="process for one SAFE for angle files output")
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

    do(indir, with_overwrite)


if __name__ == '__main__':
    try:
        begin_time = datetime.now()
        logger.info("one_safe angle starting...")
        main()
        logger.info("one_safe angle done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
