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
import os
import sys
import tempfile

from osgeo import gdal

from awards.common import const, func

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(infile, outfile, outformat="gtiff"):
    func.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)
    basic_cmd = f'gdal_calc.py --overwrite --quiet --format={outformat} ' \
                '--co="BIGTIFF=YES" --co="COMPRESS=LZW" --co="PREDICTOR=2" --co="TILED=YES" '
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
        # adjust by offset, Int16 with negative values
        tmp_outfile = fp.name
        cmd_type = '--type=Int16 '
        expression = f"A - {const.BOA_ADD_OFFSET}"
        cmd_args = f'-A {infile} --outfile={tmp_outfile} --calc="{expression}"'
        cmd = [basic_cmd + cmd_type + cmd_args]
        func.run_cmd(cmd, shell=True)

        # UInt16 without negative values
        cmd_type = '--type=UInt16 '
        expression = "(A > 0) * A + (A == 0) * 1 + (A < 0) * 0"
        cmd_args = f'-A {tmp_outfile} --outfile={outfile} --calc="{expression}"'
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
