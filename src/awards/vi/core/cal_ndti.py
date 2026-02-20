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


def do(swir1, swir1_band, swir2, swir2_band, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            return True
    if not file_util.exists(swir1) or not file_util.exists(swir2):
        logger.error("one of the input file not exists, skip. swir1: %s, swir2: %s" % (swir1, swir2))
        return False

    logger.debug("cal_ndti, swir1: %s, swir1_band: %s, swir2: %s, swir2_band: %s, outfile: %s" %
                 (swir1, swir1_band, swir2, swir2_band, outfile))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP,dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        cmd_args = '-A %s --A_band=%s -B %s --B_band=%s --outfile=%s --calc="%s"' % \
                   (swir1, swir1_band, swir2, swir2_band, tmp_outfile, vi_common.EXPR_NDTI)
        cmd = [vi_common.BASIC_CMD + cmd_args]
        if func.run_cmd(cmd, shell=True):
            # limit valid range [-10000, 10000] in Int16
            vi_common.scale_and_limit(tmp_outfile, outfile, scale_factor=10000)
            os.chmod(outfile, 0o644)
    return True


def main():
    parser = argparse.ArgumentParser(description="calculate NDTI")
    parser.add_argument("-swir1",
                        "--swir1",
                        required=True,
                        help="swir1 band input file")
    parser.add_argument("-swir1b",
                        "--swir1_band",
                        required=True,
                        help="swir1 band index")
    parser.add_argument("-swir2",
                        "--swir2",
                        required=True,
                        help="swir2 band input file")
    parser.add_argument("-swir2b",
                        "--swir2_band",
                        required=True,
                        help="swir2 band index")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    swir1 = args.swir1
    swir1_band = args.swir1_band
    swir2 = args.swir2
    swir2_band = args.swir2_band
    outfile = args.outfile

    do(swir1, swir1_band, swir2, swir2_band, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
