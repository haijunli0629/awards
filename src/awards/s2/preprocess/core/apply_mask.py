#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# build cloud mask from SCL image
#


import argparse
import logging
import sys

from awards.common import const, func
from awards.util import file_util

logger = logging.getLogger(__name__)


def do(infile, maskfile, outfile, dtype=None, nodata=None, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"apply_mask, outfile ({outfile}) exists, skip...")
        return

    if dtype is None:
        dtype = const.Int16
    if nodata is None:
        nodata = 0

    logger.debug("apply mask, infile: %s, mskfile: %s, outfile: %s, dtype: %s, nodata: %s" %
                 (infile, maskfile, outfile, dtype, nodata))
    basic_cmd = const.GDAL_CALC + ' --overwrite --quiet --format=gtiff --type=%s --NoDataValue=%s ' \
                            '--co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" ' % (dtype, nodata)
    func.mkdir_for_file(outfile)
    # mask out pixels where mask flag is not 0 (i.e. 1=cloud or 255=nodata)
    expression = f"numpy.where(B == 0, A, {nodata})"
    cmd_args = '-A %s -B %s --outfile=%s --calc="%s"' % (infile, maskfile, outfile, expression)
    cmd = [basic_cmd + cmd_args]
    logger.debug(f"cmd: {cmd}")
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="apply mask to mask out invalid pixels")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-m",
                        "--maskfile",
                        required=True,
                        help="mask file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-n",
                        "--nodata",
                        type=int,
                        required=False,
                        help="nodata value")
    parser.add_argument("-t",
                        "--dtype",
                        required=False,
                        help="data type, default: Int16")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    maskfile = args.maskfile
    outfile = args.outfile
    nodata = args.nodata
    dtype = args.dtype

    do(infile, maskfile, outfile, dtype, nodata)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
