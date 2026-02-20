#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import itertools
import logging
import os
import tempfile

import pandas as pd
from osgeo import gdal

from awards.basic_process import clip_by_shp
from awards.common import const
from awards.common.gdal_func import ImgBasicInfo
from awards.util import args_util, file_util, vrt_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do_tiling(infiles, tile_shp, outfile, with_average_fn=True, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("outfile (%s) exists, skip." % outfile)
        return True
    """
    if we make a vrt mosaic then clip the vrt, there will be some unmatched value errors
    so, here we clip all infiles by shapefile saperately, then build vrt and translate the vrt into tif file
    """
    info = ImgBasicInfo(infiles[0])
    noData = info.nodata
    if noData is None:
        noData = 0
    dirname, basename = os.path.split(outfile)
    with tempfile.TemporaryDirectory(prefix=const.PREFIX_TMP_DIR, dir=const.TMP_DIR) as tmp_dirname:
        tmp_clipped_file_list = []
        logger.debug("clip infiles by shp... infile: %s" % infiles)
        i = 1
        for infile in infiles:
            logger.debug("clip infile (%s) by shp..." % infile)
            tmp_clipped_outfile = f"{tmp_dirname}/{i}_{os.path.basename(infile)}"
            clip_by_shp.do(infile, tile_shp, tmp_clipped_outfile)
            tmp_clipped_file_list.append(tmp_clipped_outfile)
            i += 1
        logger.debug("mosaic clipped infiles: %s" % tmp_clipped_file_list)

        with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                         suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
            tmp_vrt = fp.name
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')
            ds = gdal.BuildVRT(destName=tmp_vrt, srcDSOrSrcDSTab=tmp_clipped_file_list,
                               srcNodata=noData, VRTNodata=noData)
            ds.FlushCache()
            # average for overlap pixels
            if with_average_fn:
                # this function should only be used for SR image with int16
                vrt_util.add_pixel_fn(tmp_vrt, "average", minVal=0, maxVal=10000, dtype="Int16", nodata=noData,
                                      with_clip=True)

            co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
            options = gdal.TranslateOptions(format="GTiff", creationOptions=co)
            gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options, noData=noData)
            os.chmod(outfile, 0o644)
            gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', None)  # restore default config

    return True


def do(base_indir, base_outdir,
       deg_tile: str,
       deg_tile_shp,
       utm_tiles, band,
       composite_rule="1m.10m",
       with_overwrite=False):
    deg_tile = deg_tile.upper()
    all_files = []
    suffix_list = []
    for tile in utm_tiles:
        indir = "%s/%s/%s" % (base_indir, tile, composite_rule)
        if not file_util.exists(indir):
            logger.warning("indir (%s) not exists, the tile (%s) might not be downloaded, skip." % (indir, tile))
            continue
        # list files by band name, containing time-series images
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        band_suffix = "%s.tif" % band
        files = file_util.list_files(indir, band_suffix, recursive=False)
        if len(files) == 0:
            logger.warning("no files found for deg_tile (%s) by band suffix (%s) in dir (%s), skip." %
                           (deg_tile, band_suffix, indir))
            continue

        all_files.append(files)

    all_band_files = list(itertools.chain.from_iterable(all_files))
    all_cnt = len(all_band_files)
    if all_cnt == 0:
        logger.error("no candidate files found for tile (%s) and band (%s), return..." % (deg_tile, band))
        return False

    for bandfile in all_band_files:
        filename = file_util.get_filename_in_path(bandfile)
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        suffix = filename.split('.')[1:]  # suffix -> CF_1_Month.10m.2019.04.B02.tif
        suffix_list.append(".".join(suffix))

    df = pd.DataFrame()
    df['suffix'] = suffix_list
    df['file'] = all_band_files
    # group by suffix
    files_dict = df.groupby('suffix')['file'].apply(list).to_dict()
    outdir = "%s/%s/%s" % (base_outdir, deg_tile, composite_rule)
    file_util.mkdir(outdir)
    success = True
    for key, value in files_dict.items():
        # 51TYN.CF_1_Month.10m.2019.04.B02.tif
        suffix = key
        files = value
        outfile = "%s/%s.%s" % (outdir, deg_tile, suffix)
        logger.info("all files cnt for tile (%s) and suffix (%s): %s" % (deg_tile, suffix, len(files)))
        success &= do_tiling(files, deg_tile_shp, outfile, with_average_fn=True, with_overwrite=with_overwrite)
        logger.info("done, tile (%s) and suffix (%s)" % (deg_tile, suffix))

    return success


def main():
    parser = argparse.ArgumentParser(description="tiling to degree tile for single band")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="base input dir for tiles (the tile names are the sub-directories)")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-deg_tile",
                        "--deg_tile",
                        required=True,
                        help="degree tile name, for example: n46e126")
    parser.add_argument("-utm_tiles",
                        "--utm_tiles",
                        nargs='+',
                        required=True,
                        help="utm tiles used to fit the degree tile")
    parser.add_argument("-s",
                        "--shapefile",
                        required=True,
                        help="degree tile shapefile")
    parser.add_argument("-b",
                        "--band",
                        required=True,
                        help="band name, for example: B02")
    parser.add_argument("-rule",
                        "--rule",
                        required=False,
                        help="composite rule, default: 1m.10m - 1 month in 10 meters")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    deg_tile = args.deg_tile
    utm_tiles = args.utm_tiles
    shapefile = args.shapefile
    rule = args.rule
    with_overwrite = args.with_overwrite
    band = args.band

    if rule is None:
        rule = "1m.10m"

    do(indir, outdir, deg_tile, shapefile, utm_tiles, band, rule, with_overwrite)


if __name__ == '__main__':
    try:
        main()
        import sys

        
    except Exception as e:
        logger.exception(e)
        exit(-1)
