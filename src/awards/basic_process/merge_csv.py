#!/usr/bin/env python
# coding: utf-8



import argparse
import logging

from awards.common import func
from awards.util import data_util, file_util

logger = logging.getLogger(__name__)
BATCH_SIZE = 100000


def do_by_chunk(input_dir, outfile, suffix, batch_size=BATCH_SIZE, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exist, out_csv: {outfile}")
        return

    # file_util.rmdir(outfile)  # remove outfile first in case outfile is also in indir
    all_files = func.get_filelist(input_dir, suffix)
    if len(all_files) == 0:
        logger.info("no files found by suffix: %s" % suffix)
        return

    if outfile in all_files:
        logger.warning(f"exclude outfile in csv list: {outfile}")
        all_files.remove(outfile)

    data_util.merge_csv_and_write(all_files, outfile, chunk_size=batch_size, with_overwrite=with_overwrite)


def main():
    parser = argparse.ArgumentParser(description="merge csv into one file")
    parser.add_argument("-i",
                        "--input_dir",
                        required=True,
                        help="input dir containing all csv files")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output file")
    parser.add_argument("-s",
                        "--suffix",
                        required=False,
                        default='csv',
                        help="csv file suffix")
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

    input_dir = args.input_dir
    outfile = args.outfile
    suffix = args.suffix
    batch_size = args.batch_size
    with_overwrite = args.with_overwrite

    logger.info("merge starting...")
    do_by_chunk(input_dir, outfile, suffix, batch_size, with_overwrite)
    logger.info("merge done, outfile: %s" % outfile)


if __name__ == "__main__":
    logger.info("merge csv start...")
    try:
        main()
    except Exception as e:
        logger.exception(e)
        import sys
        sys.exit(-1)
    logger.info("merge csv done...")
