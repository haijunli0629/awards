#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
#

import argparse
import logging
import os
import sys
from datetime import datetime

from osgeo import gdal

from awards.basic_process import gen_overview
from awards.common import gdal_func, yml_logging
from awards.util import args_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(indir, suffix, outfile, with_overwrite=False, with_txt=True, with_overview=True):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exists: {outfile}")
        return

    prefix = ""
    files = file_util.list_files_of(indir, prefix=prefix, suffix=suffix, recursive=False)
    if len(files) == 0:
        raise ValueError(f"no files found indir ({indir}), prefix: {prefix}, suffix: {suffix}")

    files = sorted(files)
    logger.info(f"files for vrt: {files}")

    gdal_func.layerstack(files, outfile, with_overwrite=with_overwrite, bands_desc_dict=None)

    if with_txt:
        logger.info("write files txt...")
        filelist = f"{os.path.splitext(outfile)[0]}.files.txt"
        with open(filelist, 'w') as the_file:
            for file in files:
                the_file.write(f'{file}\n')
    if with_overview:
        logger.info(f"gen_overview for file: {outfile}")
        gen_overview.do(outfile)
    logger.info(f"done: {outfile}")


def main():
    parser = argparse.ArgumentParser(description="build overview for file")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        default=".tif",
                        help="suffix to match")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    suffix = args.suffix
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(indir, suffix, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()
        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
