#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/12/10 12:50
#
#

import argparse
import logging
import sys
from datetime import datetime

from osgeo import gdal

from awards.common import gdal_func
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()

BANDS = ["Blue", "Green", "Red", "Nnir", "Swir1", "Swir2"]


def do(indir, outdir, with_overwrite=False):
    blue = BANDS[0]
    blue_files = file_util.list_files(indir, suffix=f".{blue}.tif")
    blue_files = sorted(blue_files)
    cnt = len(blue_files)
    for i, blue_file in enumerate(blue_files, start=1):
        filename = file_util.get_filename_in_path(blue_file)
        # "HLS.D30.N32W115.2024.002.Blue.tif"
        prefix = ".".join(filename.rsplit(".", 2)[:-2])
        infiles = []
        for band in BANDS:
            infile = f"{indir}/{prefix}.{band}.tif"
            if not file_util.exists(infile):
                raise ValueError(f"file not exist: {infile}")
            infiles.append(infile)
        outfile = f"{outdir}/{prefix}.ls.tif"

        if not with_overwrite and file_util.exists(outfile):
            logger.warning(f"outfile exists: {outfile}")
            continue

        bands = [1, 2, 3, 4, 5, 6]
        gdal_func.layerstack(infiles, outfile, with_overwrite=with_overwrite, bands_desc_dict=zip(bands, BANDS))
        logger.info(f"{i}/{cnt}, write outfile: {outfile}")
    logger.info("done")


def main():
    parser = argparse.ArgumentParser(description="build overview for file")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="outdir")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    with_overwrite = args.with_overwrite

    do(indir, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("deg_layerstack starting...")
        begin_time = datetime.now()
        main()
        logger.info("deg_layerstack all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
