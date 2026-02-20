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


def do(nir, nir_band, swir, swir_band, outfile, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("the target outfile exists, skip. file: %s" % outfile)
            return True
    if not file_util.exists(nir) or not file_util.exists(swir):
        logger.error("one of the input file not exists, skip. nir: %s, swir: %s" % (nir, swir))
        return False

    logger.debug("cal_ndbi, nir: %s, nir_band: %s, swir: %s, swir_band: %s, outfile: %s" %
                 (nir, nir_band, swir, swir_band, outfile))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name
        cmd_args = '-A %s --A_band=%s -B %s --B_band=%s --outfile=%s --calc="%s"' % \
                   (nir, nir_band, swir, swir_band, tmp_outfile, vi_common.EXPR_NDBI)
        cmd = [vi_common.BASIC_CMD + cmd_args]
        if func.run_cmd(cmd, shell=True):
            # limit valid range [-10000, 10000] in Int16
            vi_common.scale_and_limit(tmp_outfile, outfile, scale_factor=10000)
            os.chmod(outfile, 0o644)
    return True


def main():
    parser = argparse.ArgumentParser(description="calculate NDBI")
    parser.add_argument("-nir",
                        "--nir",
                        requinir=True,
                        help="nir band input file")
    parser.add_argument("-nirb",
                        "--nir_band",
                        requinir=True,
                        help="nir band index")
    parser.add_argument("-swir",
                        "--swir",
                        requinir=True,
                        help="swir band input file")
    parser.add_argument("-swirb",
                        "--swir_band",
                        requinir=True,
                        help="swir band index")
    parser.add_argument("-o",
                        "--outfile",
                        requinir=True,
                        help="output file")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    nir = args.nir
    nir_band = args.nir_band
    swir = args.swir
    swir_band = args.swir_band
    outfile = args.outfile

    do(nir, nir_band, swir, swir_band, outfile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)

