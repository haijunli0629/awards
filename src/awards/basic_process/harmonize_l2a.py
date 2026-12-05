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

from awards.common import const, func

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile, outformat="gtiff"):
    func.mkdir_for_file(outfile)
    basic_cmd = f'gdal_calc.py --overwrite --quiet --format={outformat} ' \
                '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
    # Promote UInt16 to signed int32 BEFORE subtracting BOA_ADD_OFFSET (1000) to avoid uint16 wraparound
    # (>1000 -> A-1000, ==1000 -> 1 to preserve valid zero reflectance distinct from 0 NoData, <1000 -> 0)
    cmd_type = '--type=UInt16 --NoDataValue=0 --hideNoData '
    offset = int(const.BOA_ADD_OFFSET)
    expression = (
        f"numpy.where(A.astype(numpy.int32) > {offset}, "
        f"A.astype(numpy.int32) - {offset}, "
        f"numpy.where(A.astype(numpy.int32) == {offset}, 1, 0))"
    )
    cmd_args = f'-A {infile} --outfile={outfile} --calc="{expression}"'
    cmd = [basic_cmd + cmd_type + cmd_args]
    func.run_cmd(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="harmonize SR by the offset of 1000")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-of",
                        "--outformat",
                        required=False,
                        default="gtiff",
                        help="output format")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    infile = args.infile
    outfile = args.outfile
    outformat = args.outformat

    do(infile, outfile, outformat)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
