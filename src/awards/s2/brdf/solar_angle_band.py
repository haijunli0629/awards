#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#

import argparse
import logging
import sys
from datetime import datetime

from osgeo import gdalconst

from awards.common import const, gdal_func
from awards.common.const import R10M
from awards.s2.brdf import c_factor
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


def do(xml, outdir, resolution=S2MetaUtil.INT_R10M, with_overwrite=False):
    if resolution is None:
        resolution = S2MetaUtil.INT_R10M
    res_str = f"{resolution}m"
    # Load the angle observations from the metadata
    tile_prefix = S2MetaUtil.get_simple_tile_base(xml)
    img_info = S2MetaUtil.get_img_base_info(xml, resolution)
    df_sza, df_saa = S2MetaUtil.get_solar_angles(xml)
    logger.info('xml: %s, tile_base: %s' % (xml, tile_prefix))

    width = img_info.width
    height = img_info.height
    proj = img_info.proj
    geos = img_info.geos

    # interpolation from 5km to resolution for solar zenith/azimuth angle values
    # store as UInt16 (0..36000) so azimuths > 327.67 deg never overflow signed Int16
    logger.info("interpolate_2d for sza...")
    # T50UQV_20190729T025549_SZA_10m.tif
    outfile_sza = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_SZA, res_str)
    if not with_overwrite and file_util.exists(outfile_sza):
        logger.warning("the target outfile exists, skip. file: %s" % outfile_sza)
    else:
        arr_sza_intp = c_factor.interp2d_as_int(df_sza.to_numpy(), width, height)
        logger.info("write for sza: %s" % outfile_sza)
        gdal_func.writeArr2Tif(outfile_sza, arr_sza_intp, 1, 0,
                               gdal_dtype=gdalconst.GDT_UInt16,
                               geos=geos,
                               proj=proj)

    logger.info("interpolate_2d for saa...")
    outfile_saa = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_SAA, res_str)
    if not with_overwrite and file_util.exists(outfile_saa):
        logger.warning("the target outfile exists, skip. file: %s" % outfile_saa)
    else:
        arr_saa_intp = c_factor.interp2d_as_int(df_saa.to_numpy(), width, height, is_azimuth=True)
        logger.info("write for saa: %s" % outfile_saa)
        gdal_func.writeArr2Tif(outfile_saa, arr_saa_intp, 1, 0,
                               gdal_dtype=gdalconst.GDT_UInt16,
                               geos=geos,
                               proj=proj)


def main():
    """
    Generate solar angle bands for Sentinel-2 L2A data based on metadata xml file and interpolation
    """
    parser = argparse.ArgumentParser(description="Generate solar angle bands for Sentinel-2")
    parser.add_argument("-x",
                        "--xml_metadata",
                        required=True,
                        help="XML metadata file path, MTD_TL.xml, usually is located in standard SAFE directory")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output directory for all output files")
    parser.add_argument("-r",
                        "--resolution",
                        required=False,
                        type=int,
                        default=S2MetaUtil.INT_R10M,
                        help="resolution, default is 10, i.e. 10m")
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    xml = args.xml_metadata
    outdir = args.outdir
    resolution = args.resolution
    with_overwrite = args.with_overwrite
    do(xml, outdir, resolution, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("solar_angle_band starting...")
        begin_time = datetime.now()
        main()
        logger.info("solar_angle_band all done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
