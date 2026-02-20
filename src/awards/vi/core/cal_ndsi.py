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


def do(green, green_band, swir, swir_band, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            return True
    if not file_util.exists(green) or not file_util.exists(swir):
        logger.error("one of the input file not exists, skip. green: %s, swir: %s" % (green, swir))
        return False

    logger.debug("cal_ndsi, green: %s, green_band: %s, swir: %s, swir_band: %s, outfile: %s" %
                 (green, green_band, swir, swir_band, outfile))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        cmd_args = '-A %s --A_band=%s -B %s --B_band=%s --outfile=%s --calc="%s"' % \
                   (green, green_band, swir, swir_band, tmp_outfile, vi_common.EXPR_NDSI)
        cmd = [vi_common.BASIC_CMD + cmd_args]
        if func.run_cmd(cmd, shell=True):
            # limit valid range [-10000, 10000] in Int16
            vi_common.scale_and_limit(tmp_outfile, outfile, scale_factor=10000)
            os.chmod(outfile, 0o644)

    return True


def main():
    parser = argparse.ArgumentParser(description="calculate NDSI")
    parser.add_argument("-g",
                        "--green",
                        requigreen=True,
                        help="green band input file")
    parser.add_argument("-gb",
                        "--green_band",
                        requigreen=True,
                        help="green band index")
    parser.add_argument("-swir",
                        "--swir",
                        requigreen=True,
                        help="swir band input file")
    parser.add_argument("-swirb",
                        "--swir_band",
                        requigreen=True,
                        help="swir band index")
    parser.add_argument("-o",
                        "--outfile",
                        requigreen=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    green = args.green
    green_band = args.green_band
    swir = args.swir
    swir_band = args.swir_band
    outfile = args.outfile

    do(green, green_band, swir, swir_band, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
