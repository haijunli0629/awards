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
import tempfile

from osgeo import gdal

from awards.basic_process import clip_by_shp
from awards.common import const
from awards.util import vrt_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def _do_tiling(infiles, tile_shp, outfile):
    dirname, basename = os.path.split(outfile)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_clipped_file_list = []
        logger.debug("clip infiles by shp...")
        for infile in infiles:
            tmp_clipped_outfile = "%s/%s" % (tmp_dirname, os.path.basename(infile))
            clip_by_shp.do(infile, tile_shp, tmp_clipped_outfile)
            tmp_clipped_file_list.append(tmp_clipped_outfile)

        logger.debug("mosaic clipped infiles...")
        with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
            tmp_vrt = fp.name
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')
            gdal.BuildVRT(destName=tmp_vrt, srcDSOrSrcDSTab=tmp_clipped_file_list)
            # average for overlap pixels
            vrt_util.add_pixel_fn(tmp_vrt, "average", minVal=0, maxVal=10000, dtype="Int16", nodata=const.Zero, with_clip=True)

            co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
            options = gdal.TranslateOptions(format="GTiff", creationOptions=co)
            gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
            os.chmod(outfile, 0o644)
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', None)  # restore default config


def main():
    parser = argparse.ArgumentParser(description="tiling to degree tile for single band")
    parser.add_argument("-infiles",
                        "--infiles",
                        nargs='+',
                        required=True,
                        help="utm tiles used to fit the degree tile")
    parser.add_argument("-s",
                        "--shapefile",
                        required=True,
                        help="degree tile shapefile")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="outfile")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infiles = args.infiles
    outfile = args.outfile
    shapefile = args.shapefile

    _do_tiling(infiles, shapefile, outfile)


if __name__ == '__main__':
    try:
        main()
        import sys

        
    except Exception as e:
        logger.exception(e)
        exit(-1)
