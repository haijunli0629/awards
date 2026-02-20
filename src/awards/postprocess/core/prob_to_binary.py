#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
#



import argparse
import logging
import os
import shutil
import sys
import tempfile

from awards.common import const, func
from awards.util import args_util, file_util
from awards.vi.core.vi_common import BASIC_CMD_WITHOUT_TYPE

logger = logging.getLogger(__name__)


def do(infile, threshold, outfile, nodata=const.UInt8_NoData, with_overwrite=False):
    if not with_overwrite:
        if file_util.exists(outfile):
            logger.warning("outfile (%s) exists, skip." % outfile)
            return

    logger.info("prob2bin running, infile: %s, outfile: %s" % (infile, outfile))
    func.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_outfile = fp.name

        other_args = ' --type=%s --NoDataValue=%s' % (const.GDT_Byte, nodata)
        expression = '1 * (A >= {0}) + 0 * (A < {0})'.format(threshold)
        cmd_args = ' -A %s --allBands=A --outfile=%s --calc="%s"' % (infile, tmp_outfile, expression)
        cmd = [BASIC_CMD_WITHOUT_TYPE + other_args + cmd_args]
        if func.run_cmd(cmd, shell=True):
            shutil.copyfile(tmp_outfile, outfile)
            os.chmod(outfile, 0o644)

    logger.info("prob2bin done...")


def main():
    parser = argparse.ArgumentParser(description="probability to binary map")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file")
    parser.add_argument("-ts",
                        "--threshold",
                        required=True,
                        help="threshold of probability")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    threshold = args.threshold
    with_overwrite = args.with_overwrite

    do(infile, threshold, outfile, with_overwrite=with_overwrite)


if __name__ == '__main__':
    try:
        main()
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
