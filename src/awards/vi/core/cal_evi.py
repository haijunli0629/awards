#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import logging
import os
import sys
import tempfile

from awards.common import const, func
from awards.util import file_util
from awards.vi.core import vi_common

logger = logging.getLogger(__name__)


def do(blue, blue_band, red, red_band, nir, nir_band, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            return True

    if not file_util.exists(blue) or not file_util.exists(red) or not file_util.exists(nir):
        logger.error("one of the input file not exists, skip. blue: %s, red: %s, nir: %s" %
                     (blue, red, nir))
        return False

    logger.debug("cal_evi, blue: %s, blue_band: %s, red: %s, red_band: %s, nir: %s, nir_band: %s, outfile: %s" %
                 (blue, blue_band, red, red_band, nir, nir_band, outfile))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        # change SR to real values to calculate EVI
        expr = vi_common.FORMAT_EVI.format(0.0001)
        cmd_args = '-A %s --A_band=%s -B %s --B_band=%s -C %s --C_band=%s --outfile=%s --calc="%s"' % \
                   (blue, blue_band, red, red_band, nir, nir_band, tmp_outfile, expr)
        cmd = [vi_common.BASIC_CMD + cmd_args]
        if func.run_cmd(cmd, shell=True):
            # scale to Int16
            vi_common.scale_and_limit(tmp_outfile, outfile, scale_factor=10000)
            os.chmod(outfile, 0o644)
    return True


def main():
    parser = argparse.ArgumentParser(description="calculate EVI")
    parser.add_argument("-b",
                        "--blue",
                        required=True,
                        help="blue band input file")
    parser.add_argument("-bb",
                        "--blue_band",
                        required=True,
                        help="blue band index")
    parser.add_argument("-r",
                        "--red",
                        required=True,
                        help="red band input file")
    parser.add_argument("-rb",
                        "--red_band",
                        required=True,
                        help="red band index")
    parser.add_argument("-nir",
                        "--nir",
                        required=True,
                        help="nir band input file")
    parser.add_argument("-nirb",
                        "--nir_band",
                        required=True,
                        help="nir band index")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    blue = args.blue
    blue_band = args.blue_band
    red = args.red
    red_band = args.red_band
    nir = args.nir
    nir_band = args.nir_band
    outfile = args.outfile

    do(blue, blue_band, red, red_band, nir, nir_band, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
