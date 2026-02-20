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

from awards.basic_process import subset_size
from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(indir, ext_file, outdir, with_overwrite=False):
    files = file_util.list_files(indir, suffix=".tif", recursive=False)
    if len(files) == 0:
        logger.warning(f"no files found in dir ({indir}) with suffix .tif")
    for infile in files:
        filename = file_util.get_filename_in_path(infile)
        outfile = f"{outdir}/{filename}"
        subset_size.do(infile, ext_file, outfile, with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="clip tif file in dir by shapefile")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("-ext_file",
                        "--ext_file",
                        required=True,
                        help="extent file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    outdir = args.outdir
    ext_file = args.ext_file
    with_overwrite = args.with_overwrite

    do(indir, ext_file, outdir, with_overwrite)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)

