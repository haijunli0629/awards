#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/25, 11:18
#
#

import argparse
import logging
import sys
from datetime import datetime

from osgeo import gdal

from awards.common import yml_logging
from awards.postprocess.core import extract_rasters_to_pt_shp
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()
FIELD_FID = "FID"


def main():
    parser = argparse.ArgumentParser(description="extract rasters to points in shapefile")
    parser.add_argument("-i",
                        "--infiles",
                        nargs='+',
                        required=True,
                        help="input raster files")
    parser.add_argument("-s",
                        "--shp",
                        required=True,
                        help="point shapefile")
    parser.add_argument("-id_field",
                        "--id_field",
                        required=False,
                        default=FIELD_FID,
                        help="id field in point shapefile, default: FID in the feature")
    parser.add_argument("-out_csv",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infiles = args.infiles
    shp = args.shp
    id_field = args.id_field
    out_csv = args.out_csv
    with_overwrite = args.with_overwrite

    logger.info("infiles: %s, shp: %s, id_field: %s, out_csv: %s" % (infiles, shp, id_field, out_csv))
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"outfile exists: {out_csv}, skip")
        return

    df = extract_rasters_to_pt_shp.extract_to_pt(infiles, shp, id_field=id_field)
    file_util.mkdir_for_file(out_csv)
    df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.3f')


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()

        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
