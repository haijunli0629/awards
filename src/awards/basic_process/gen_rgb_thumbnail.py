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

from awards.common import func, gdal_func
from awards.util import file_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def do(indir, resolution, red="B8A", green="B04", blue="B03", outfile=None):
    if outfile is None:
        prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(indir, suffix=f"_AOT_{resolution}.jp2")
        outfile = "{0}/out/{1}_Thumb_{2}.jpg".format(indir, prefix, resolution)
    func.mkdir_for_file(outfile)

    red_file = file_util.get_first_filename(indir, "_%s_%s.jp2" % (red, resolution))
    green_file = file_util.get_first_filename(indir, "_%s_%s.jp2" % (green, resolution))
    blue_file = file_util.get_first_filename(indir, "_%s_%s.jp2" % (blue, resolution))
    gdal_func.gen_rgb_thumb(red_file, green_file, blue_file, outfile)


def main():
    parser = argparse.ArgumentParser(description="generate RGB thumbnail with NIR/Red/Green")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-r",
                        "--resolution",
                        required=False,
                        default="20m",
                        help="resolution, e.g. 10m or 20m, default: 20m")
    parser.add_argument("-o",
                        "--outfile",
                        required=False,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir = args.indir
    resolution = args.resolution
    outfile = args.outfile

    do(indir, resolution, outfile=outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
