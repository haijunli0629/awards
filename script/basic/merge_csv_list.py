#!/usr/bin/env python
# coding: utf-8
import argparse
import logging

from awards.common import yml_logging
from awards.util import data_util, file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)
BATCH_SIZE = 500000


def do_by_chunk(infiles, outfile, batch_size=BATCH_SIZE, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist, out_csv: {outfile}")
        return

    if outfile in infiles:
        logger.warning(f"exclude outfile in csv list: {outfile}")
        infiles.remove(outfile)

    data_util.merge_csv_and_write(infiles, outfile, chunk_size=batch_size, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="merge csv into one file")
    parser.add_argument("-i",
                        "--infiles",
			            nargs="+",
                        required=True,
                        help="all csv files")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-b",
                        "--batch_size",
                        required=False,
                        type=int,
                        default=BATCH_SIZE,
                        help="csv file suffix")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args = parser.parse_args()

    infiles = args.infiles
    outfile = args.outfile
    batch_size = args.batch_size
    with_overwrite = args.with_overwrite

    logger.info("merge starting...")
    do_by_chunk(infiles, outfile, batch_size, with_overwrite)
    logger.info("merge done, outfile: %s" % outfile)


if __name__ == "__main__":
    try:
        
        logger.info("start...")
        
        main()
    
        logger.info("done...")
    except Exception as e:
        logger.exception(e)
        import sys
        sys.sys.exit(-1)
