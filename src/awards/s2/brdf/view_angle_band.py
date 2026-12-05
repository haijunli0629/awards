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
from awards.common.const import R10M, X_WINDOW_SIZE, Y_WINDOW_SIZE
from awards.s2.brdf import c_factor, rios_impl_brdf
from awards.util import args_util, file_util
from awards.util.rs_file_util import S2MetaUtil

logger = logging.getLogger(__name__)


def do(xml, outdir, resolution=S2MetaUtil.INT_R10M, band_list=const.S2_SR_LIST, with_overwrite=False):
    if resolution is None:
        resolution = S2MetaUtil.INT_R10M
    res_str = f"{resolution}m"
    # Load the angle observations from the metadata
    tile_prefix = S2MetaUtil.get_simple_tile_base(xml)
    img_info = S2MetaUtil.get_img_base_info(xml, resolution)
    width = img_info.width
    height = img_info.height
    proj = img_info.proj
    geos = img_info.geos

    logger.info('xml: %s, tile_base: %s' % (xml, tile_prefix))
    vza_dict, vaa_dict = S2MetaUtil.get_view_angles(xml)

    vza_files = []
    vaa_files = []
    for band_id, band_name in const.S2_BANDS_ORDER.items():
        if band_name not in band_list:
            logger.warning("only precess band_list: %s, skip current band: %s" % (band_list, band_name))
            continue
        logger.info("band_id: %s, band_name: %s" % (band_id, band_name))
        arr_vza = vza_dict[band_name]
        arr_vaa = vaa_dict[band_name]

        # interpolation from 5km to resolution for view zenith/azimuth angle values
        # store as UInt16 (0..36000) so azimuths > 327.67 deg never overflow signed Int16
        logger.info("interpolate_2d for vza...")
        outfile_vza = "%s/%s_%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VZA, band_name, res_str)
        vza_files.append(outfile_vza)
        if not with_overwrite and file_util.exists(outfile_vza):
            logger.warning("the target outfile exists, skip. file: %s" % outfile_vza)
        else:
            # T50UQV_20190729T025549_SZA_10m.tif
            arr_vza_intp = c_factor.interp2d_as_int(arr_vza, width, height)
            logger.info("write for vza: %s" % outfile_vza)
            gdal_func.writeArr2Tif(outfile_vza, arr_vza_intp, 1, noData=const.Zero,
                                   gdal_dtype=gdalconst.GDT_UInt16,
                                   geos=geos,
                                   proj=proj)
            del arr_vza_intp

        logger.info("interpolate_2d for vaa...")
        outfile_vaa = "%s/%s_%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VAA, band_name, res_str)
        vaa_files.append(outfile_vaa)
        if not with_overwrite and file_util.exists(outfile_vaa):
            logger.warning("the target outfile exists, skip. file: %s" % outfile_vaa)
        else:
            arr_vaa_intp = c_factor.interp2d_as_int(arr_vaa, width, height, is_azimuth=True)
            logger.info("write for vaa: %s" % outfile_vaa)
            gdal_func.writeArr2Tif(outfile_vaa, arr_vaa_intp, 1, noData=const.Zero,
                                   gdal_dtype=gdalconst.GDT_UInt16,
                                   geos=geos,
                                   proj=proj)
            del arr_vaa_intp

    outfile_vza_mean = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VZA_MEAN, res_str)
    if not with_overwrite and file_util.exists(outfile_vza_mean):
        logger.warning("the target outfile exists, skip. file: %s" % outfile_vza_mean)
    else:
        logger.info("calculate for vza_mean: %s" % outfile_vza_mean)
        rios_impl_brdf.average(vza_files, outfile_vza_mean, x_window_size=X_WINDOW_SIZE, y_window_size=Y_WINDOW_SIZE)

    outfile_vaa_mean = "%s/%s_%s_%s.tif" % (outdir, tile_prefix, const.ANGLE_VAA_MEAN, res_str)
    if not with_overwrite and file_util.exists(outfile_vaa_mean):
        logger.warning("the target outfile exists, skip. file: %s" % outfile_vaa_mean)
    else:
        logger.info("calculate for vaa_mean: %s" % outfile_vaa_mean)
        rios_impl_brdf.average_azimuth(vaa_files, outfile_vaa_mean, x_window_size=X_WINDOW_SIZE, y_window_size=Y_WINDOW_SIZE)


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
    args_util.add_arg_for_overwrite(parser)
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    xml = args.xml_metadata
    outdir = args.outdir
    resolution = args.resolution
    band_list = args.band_list
    with_overwrite = args.with_overwrite

    if band_list is None:
        band_list = const.S2_SR_LIST

    do(xml, outdir, resolution, band_list, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("view_angle_band starting...")
        begin_time = datetime.now()
        main()
        logger.info("view_angle_band all done, running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
