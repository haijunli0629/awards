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

from osgeo import gdal

from awards.common import func, gdal_func
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(in_shp, ext_file, out_raster,
       gdal_dtype_name="Byte",
       xres=0.0001,
       yres=0.0001,
       burn_value=0,
       nodata=None,
       with_overwrite=False):
    if not with_overwrite and file_util.exists(out_raster):
        logger.warning("outfile (%s) exists, skip." % out_raster)
        return

    xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates_shp(ext_file)

    # # write tif with fixed value of 0 (no soy)
    # gdal_rasterize  -tr 0.0001 0.0001 -ot Byte -co BIGTIFF=YES -co COMPRESS=LZW -co PREDICTOR=2 -co TILED=YES -burn 0 -a_nodata \
    #   -te 86.6760000 44.1650000 86.8510000 44.3050000 $indir/E_02_map.10m.shp $outdir/E_02_map.10m.tif
    basic_cmd = "gdal_rasterize -co BIGTIFF=YES -co COMPRESS=LZW -co PREDICTOR=2 -co TILED=YES "
    if nodata is None:
        args_cmd = "-tr %s %s -ot %s -burn %s -te %s %s %s %s " % \
                   (xres, yres, gdal_dtype_name, burn_value, xmin, ymin, xmax, ymax)
    else:
        args_cmd = "-tr %s %s -ot %s -burn %s -a_nodata %s -te %s %s %s %s " % \
                   (xres, yres, gdal_dtype_name, burn_value, nodata, xmin, ymin, xmax, ymax)
    in_out_args = "%s %s" % (in_shp, out_raster)
    cmd = [basic_cmd + args_cmd + in_out_args]

    logger.info(f"cmd: {cmd}")
    func.run_cmd(cmd, shell=True)
    logger.info("done...")


def main():
    parser = argparse.ArgumentParser(description="convert shapefile to raster")
    parser.add_argument("-i",
                        "--in_shp",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--out_raster",
                        required=True,
                        help="output raster")
    parser.add_argument("-ext_file",
                        "--ext_file",
                        required=True,
                        help="extent file")
    parser.add_argument("-xres",
                        "--x_resolution",
                        required=True,
                        help="x resolution")
    parser.add_argument("-yres",
                        "--y_resolution",
                        required=True,
                        help="y resolution")
    parser.add_argument("-ot",
                        "--out_type",
                        required=True,
                        help="out type name")
    parser.add_argument("-burn",
                        "--burn_value",
                        required=True,
                        help="fill value")
    parser.add_argument("-n",
                        "--nodata_value",
                        required=False,
                        default=None,
                        help="nodata value")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    in_shp = args.in_shp
    ext_file = args.ext_file
    out_raster = args.out_raster
    x_resolution = args.x_resolution
    y_resolution = args.y_resolution
    out_type = args.out_type
    burn_value = args.burn_value
    nodata_value = args.nodata_value
    with_overwrite = args.with_overwrite

    do(in_shp, ext_file, out_raster, gdal_dtype_name=out_type, xres=x_resolution, yres=y_resolution, burn_value=burn_value,
       nodata=nodata_value, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
