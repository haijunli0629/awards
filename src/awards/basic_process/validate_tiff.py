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

logger = logging.getLogger(__name__)
FLAG_INVALID = "Invalid"


def do(infile):
    is_valid = True
    ds = None
    try:
        gdal.ErrorReset()
        ds = gdal.Open(infile)
        if ds is None or ds.RasterCount == 0:
            is_valid = False
        else:
            for i in range(ds.RasterCount):
                band = ds.GetRasterBand(i + 1)
                if band is None:
                    is_valid = False
                    break
                band.Checksum()
                err_code = gdal.GetLastErrorType()
                if err_code != 0:
                    is_valid = False
                    break
    except Exception as exp:
        logger.exception(f"exception for infile: {infile}, exp: {exp}")
        is_valid = False
    finally:
        ds = None

    if is_valid:
        logger.info("validate_tiff, good tiff: %s" % infile)
    else:
        logger.error("validate_tiff, invalid tiff: %s" % infile)
    return is_valid


def main():
    parser = argparse.ArgumentParser(description="check if tiff file is valid")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile

    do(infile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
