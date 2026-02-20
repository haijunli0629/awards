#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2026/01/20 17:36
#
#

import argparse
import logging
import sys
import tempfile
from datetime import datetime

from osgeo import gdal

from awards.basic_process import clip_by_shp
from awards.common import const
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(indir, suffix_tif, tiles, shp, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist: {outfile}")
        return

    cnt = len(tiles)
    infiles = []
    for i, tile in enumerate(tiles, start=1):
        infile = file_util.list_files_of(root=indir, prefix=tile, suffix=suffix_tif, recursive=False)[0]
        assert file_util.exists(infile)
        logger.info(f"{i}/{cnt}, add tile to vrt: {tile}, infile: {infile}")
        infiles.append(infile)

    basename = file_util.get_filename_in_path(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        logger.info("building vrt: %s" % tmp_vrt)
        gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')
        gdal.BuildVRT(destName=tmp_vrt, srcDSOrSrcDSTab=infiles)

        clip_by_shp.do(tmp_vrt, shp, outfile, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="resample MODIS to 30m (0.00025 degree)")
    parser.add_argument('-i',
                        '--indir',
                        help='input dir',
                        required=True)
    parser.add_argument('-shp',
                        '--shp',
                        required=True,
                        help="shapefile used for clipping")
    parser.add_argument('-s',
                        '--suffix_tif',
                        required=True,
                        help="suffix of tif")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    args_util.add_arg_for_tiles(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix_tif = args.suffix_tif
    outfile = args.outfile
    shp = args.shp
    with_overwrite = args.with_overwrite

    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    tiles = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do(indir, suffix_tif, tiles, shp, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("build_vrt_clip starting...")
        begin_time = datetime.now()

        main()

        logger.info("build_vrt_clip all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
