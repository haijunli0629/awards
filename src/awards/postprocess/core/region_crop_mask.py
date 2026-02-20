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
from datetime import datetime

from awards.common import const, func
from awards.util import args_util, file_util
from awards.vi.core.vi_common import BASIC_CMD_WITHOUT_TYPE

logger = logging.getLogger(__name__)


def _ensure_exists(file):
    if not file_util.exists(file):
        raise ValueError("file (%s) not exists!" % file)


def do(infile, region_mask, crop_mask, region_ids, outfile, out_gdtype=const.GDT_Byte, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return
    _ensure_exists(infile)
    _ensure_exists(region_mask)
    _ensure_exists(crop_mask)

    logger.info("region_crop_mask running, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)

    other_args = ' --type=%s' % out_gdtype
    expression = 'numpy.isin(A, {0}) * (B * C) + numpy.logical_not(numpy.isin(A, {0})) * B'.format(region_ids)
    cmd_args = ' -A %s --A_band=1 -B %s --B_band=1 -C %s --C_band=1 --outfile=%s --calc="%s"' \
               % (region_mask, infile, crop_mask, outfile, expression)
    cmd = [BASIC_CMD_WITHOUT_TYPE + other_args + cmd_args]
    func.run_cmd(cmd, shell=True)

    logger.debug("region_crop_mask done...")


def main():
    parser = argparse.ArgumentParser(description="apply regional cropland mask on raster by region id list")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input raster file")
    parser.add_argument("-region_mask",
                        "--region_mask",
                        required=True,
                        help="region (province/city) grids mask")
    parser.add_argument("-crop_mask",
                        "--crop_mask",
                        required=True,
                        help="cropland grids mask")
    parser.add_argument("-region_ids",
                        "--region_ids",
                        nargs='+',
                        type=int,
                        required=True,
                        help="region IDs in region mask that should be masked out by cropland mask")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="outfile")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    region_mask = args.region_mask
    crop_mask = args.crop_mask
    region_ids = args.region_ids
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(infile, region_mask, crop_mask, region_ids, outfile, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("region_crop_mask starting...")
        begin_time = datetime.now()
        main()

        logger.info("region_crop_mask all done. running_time: %s" % (datetime.now() - begin_time))
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
