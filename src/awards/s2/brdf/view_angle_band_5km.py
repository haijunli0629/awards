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

import numpy as np
from osgeo import gdalconst

from awards.s2.brdf.c_factor import ANGLE_SCALE
from awards.common import const, gdal_func
from awards.util import args_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


def do(xml, outdir, resolution=S2MetaUtil.INT_R10M, band_list=const.S2_SR_LIST):
    if resolution is None:
        resolution = S2MetaUtil.INT_R10M
    # Load the angle observations from the metadata
    tile_prefix = S2MetaUtil.get_simple_tile_base(xml)
    img_base_info = S2MetaUtil.get_img_base_info(xml, resolution)

    proj = img_base_info.proj
    geos = list(img_base_info.geos)
    geos[1] = 5000
    geos[5] = -5000
    geos = tuple(geos)

    logger.info('xml: %s, tile_base: %s' % (xml, tile_prefix))
    vza_dict, vaa_dict = S2MetaUtil.get_view_angles(xml)

    for band_id, band_name in const.S2_BANDS_ORDER.items():
        if band_name not in band_list:
            logger.warning("only precess band_list: %s, skip current band: %s" % (band_list, band_name))
            continue
        logger.info("band_id: %s, band_name: %s" % (band_id, band_name))
        arr_vza_raw = np.asarray(vza_dict[band_name], dtype=np.float64)
        arr_vza = np.where(np.isfinite(arr_vza_raw), np.rint(np.where(np.isfinite(arr_vza_raw), arr_vza_raw, 0.0) * ANGLE_SCALE), 0).astype(np.uint16)
        arr_vaa_raw = np.asarray(vaa_dict[band_name], dtype=np.float64)
        arr_vaa = np.where(np.isfinite(arr_vaa_raw), np.rint(np.where(np.isfinite(arr_vaa_raw), arr_vaa_raw % 360.0, 0.0) * ANGLE_SCALE), 0).astype(np.uint16)
        # store as UInt16 (0..36000) so azimuths > 327.67 deg never overflow signed Int16
        # T50UQV_20190729T025549_SZA_5km.tif
        outfile_sza = "%s/%s_%s_%s_%sm.tif" % (outdir, tile_prefix, const.ANGLE_VZA, band_name, "5k")
        logger.info("write for vza: %s" % outfile_sza)
        gdal_func.writeArr2Tif(outfile_sza, arr_vza, 1, 0,
                               gdal_dtype=gdalconst.GDT_UInt16,
                               geos=geos,
                               proj=proj)

        outfile_saa = "%s/%s_%s_%s_%sm.tif" % (outdir, tile_prefix, const.ANGLE_VAA, band_name, "5k")
        logger.info("write for vaa: %s" % outfile_saa)
        gdal_func.writeArr2Tif(outfile_saa, arr_vaa, 1, 0,
                               gdal_dtype=gdalconst.GDT_UInt16,
                               geos=geos,
                               proj=proj)


def main():
    """
    Generate view angle bands for Sentinel-2 L2A data based on metadata xml file and interpolation
    """
    parser = argparse.ArgumentParser(description="Generate view angle bands for Sentinel-2")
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
    args_util.add_arg_for_band_list(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    xml = args.xml_metadata
    outdir = args.outdir
    resolution = args.resolution
    band_list = args.band_list

    if band_list is None:
        band_list = const.S2_SR_LIST

    do(xml, outdir, resolution, band_list)


if __name__ == '__main__':
    try:
        logger.info("view_angle_band_5km starting...")
        begin_time = datetime.now()
        main()
        logger.info("view_angle_band_5km all done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
