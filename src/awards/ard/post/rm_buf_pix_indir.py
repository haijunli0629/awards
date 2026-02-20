#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/04/06 08:26
#
#
#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/04/05 16:28
#
#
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
import sys
from datetime import datetime

from ard.post import rm_buf_pix
from osgeo import gdal

from awards.util import args_util, file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


def do(indir, met_conf, outdir, with_overwrite=False, with_round_bnd=False):
    if met_conf is None:
        infiles = file_util.list_files(indir, suffix=".tif", recursive=False)
        cnt = len(infiles)
        i = 1
        for infile in infiles:
            filename = file_util.get_filename_in_path(infile)
            outfile = f"{outdir}/{filename}"
            logger.info(f"{i}/{cnt}, infile: {infile}, outfile: {outfile}")
            rm_buf_pix.do(infile, outfile, with_overwrite, with_round_bnd)
            i += 1
    else:
        met_bands = file_util.read_lines(met_conf)
        cnt = len(met_bands)
        i = 1
        for met in met_bands:
            infile = f"{indir}/{met}.tif"
            outfile = f"{outdir}/{met}.tif"
            logger.info(f"{i}/{cnt}, infile: {infile}, outfile: {outfile}")
            rm_buf_pix.do(infile, outfile, with_overwrite, with_round_bnd)
            i += 1


def main():
    parser = argparse.ArgumentParser(description="remove bufferred 2 pixel, 4004x4004 -> 4000x4000")
    parser.add_argument("-i",
                        "--indir",
                        required=True,
                        help="input dir")
    parser.add_argument("-c",
                        "--met_conf",
                        required=False,
                        default=None,
                        help="config file containing all the metrics bands")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output dir")
    parser.add_argument("--with-round-bnd",
                        dest="with_round_bnd",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir = args.indir
    met_conf = args.met_conf
    outdir = args.outdir
    with_overwrite = args.with_overwrite
    with_round_bnd = args.with_round_bnd

    do(indir, met_conf, outdir, with_overwrite, with_round_bnd)


if __name__ == '__main__':
    try:
        logger.info("remove_buf_pix_indir starting...")
        begin_time = datetime.now()
        main()
        logger.info("remove_buf_pix_indir all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
