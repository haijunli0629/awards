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
import os
import sys
import tempfile

from awards.common import const, func
from awards.util import file_util
from awards.vi.core import vi_common

logger = logging.getLogger(__name__)


def do(red, red_band, re1, re1_band, re2, re2_band, re3, re3_band, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            return True

    if not file_util.exists(red) or not file_util.exists(re1) \
            or not file_util.exists(re2) or not file_util.exists(re3):
        logger.error("one of the input file not exists, skip. red: %s, "
                     "re1: %s, re2: %s, re3: %s" % (red, re1, re2, re3))
        return False

    logger.debug("cal_ireci, red: %s, red_band: %s, re1: %s, re1_band: %s, re2: %s, re2_band: %s, re3: %s, "
                 "re3_band: %s, outfile: %s" % (red, red_band, re1, re1_band, re2, re2_band, re3, re3_band, outfile))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        expr = vi_common.FORMAT_IRECI.format(0.0001)
        cmd_args = '-A %s --A_band=%s -B %s --B_band=%s -C %s --C_band=%s -D %s --D_band=%s ' \
                   '--outfile=%s --calc="%s"' % \
                   (red, red_band, re1, re1_band, re2, re2_band, re3, re3_band, tmp_outfile, expr)
        cmd = [vi_common.BASIC_CMD + cmd_args]
        if func.run_cmd(cmd, shell=True):
            vi_common.scale_and_limit(tmp_outfile, outfile, scale_factor=10000, ini_min_val=-3, ini_max_val=3)
            os.chmod(outfile, 0o644)

    return True


def main():
    parser = argparse.ArgumentParser(description="calculate REP")
    parser.add_argument("-r",
                        "--red",
                        required=True,
                        help="red band input file")
    parser.add_argument("-rb",
                        "--red_band",
                        required=True,
                        help="red band index")
    parser.add_argument("-re1",
                        "--re1",
                        required=True,
                        help="red-edge 1 band input file")
    parser.add_argument("-re1b",
                        "--re1_band",
                        required=True,
                        help="red-edge 1 band index")
    parser.add_argument("-re2",
                        "--re2",
                        required=True,
                        help="red-edge 2 band input file")
    parser.add_argument("-re2b",
                        "--re2_band",
                        required=True,
                        help="red-edge 2 band index")
    parser.add_argument("-re3",
                        "--re3",
                        required=True,
                        help="red-edge 3 band input file")
    parser.add_argument("-re3b",
                        "--re3_band",
                        required=True,
                        help="red-edge 3 band index")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    red = args.red
    red_band = args.red_band
    re1 = args.re1
    re1_band = args.re1_band
    re2 = args.re2
    re2_band = args.re2_band
    re3 = args.re3
    re3_band = args.re3_band
    outfile = args.outfile

    do(red, red_band, re1, re1_band, re2, re2_band, re3, re3_band, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
