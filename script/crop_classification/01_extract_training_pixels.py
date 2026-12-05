#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#
# import __init__ to add py scripts root dir into system path
import argparse
import logging
import sys
from datetime import datetime

from awards.common import const, yml_logging
from awards.ml.rf import gen_random_pixels
from awards.util import file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)


def do_parallel(tile_id, indir_met, outdir, tgt_file, conf, pos_pct, neg_pct,
                year, tgt_class, out_nodata=const.Int16_NoData, tgt_code=1,
                with_overwrite=False, with_exact_met=False):
    file_util.mkdir(outdir)
    out_csv = f"{outdir}/{tile_id}.p{pos_pct}.n{neg_pct}.{tgt_class}.csv"
    out_sample_tif = f"{outdir}/{tile_id}.p{pos_pct}.n{neg_pct}.{tgt_class}.tif"
    if not with_overwrite and file_util.exists(out_csv) and file_util.exists(out_sample_tif):
        logger.warning(f"outfile exist, out_csv: {out_csv}, out_sample_tif: {out_sample_tif}")
        return

    if not file_util.exists(indir_met):
        raise ValueError(f"indir_met not exists: {indir_met}.")
    if not file_util.exists(tgt_file):
        raise ValueError(f"tgt_tif not exists: {tgt_file}")

    gen_random_pixels.do(
        tile_id, indir_met, conf, tgt_file,
        pos_pct, neg_pct, out_csv, out_sample_tif,
        year=year, tgt_class=tgt_class, with_tif=True,
        out_nodata=out_nodata, tgt_code=tgt_code,
        with_exact_met=with_exact_met,
    )


def main():
    parser = argparse.ArgumentParser(description="MPI - generate random pixels from degree tiff files")
    parser.add_argument("-indir_met",
                        "--indir_met",
                        required=True,
                        help="base input dir of SR for tiles (the block names are the sub-directories)")
    parser.add_argument("-tile_id",
                        "--tile_id",
                        required=True,
                        help="tile id: N40W100")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="base output dir")
    parser.add_argument("-tgt",
                        "--target_file",
                        required=True,
                        help="target referrence map")
    parser.add_argument("-c",
                        "--conf",
                        required=True,
                        help="config file which defines metrics list")
    parser.add_argument("-pos_pct",
                        "--pos_pct",
                        required=True,
                        type=float,
                        help="percent of positive class pixels")
    parser.add_argument("-neg_pct",
                        "--neg_pct",
                        required=True,
                        type=float,
                        help="percent of negative class pixels")
    parser.add_argument("-y",
                        "--year",
                        required=True,
                        type=int,
                        help="year of samples")
    parser.add_argument("-tgt_code",
                        "--tgt_code",
                        required=False,
                        type=int,
                        help="target class code, default: 1")
    parser.add_argument("-tgt_clz",
                        "--tgt_class",
                        required=True,
                        help="target class name, corn/soy")
    parser.add_argument("-nodata",
                        "--nodata",
                        required=False,
                        type=int,
                        default=const.Int16_NoData,
                        help="no data value")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    parser.add_argument("--with-exact-met",
                        dest="with_exact_met",
                        action='store_true',
                        help="whether to use metrics name as exact filename, default is False")
    
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    indir_met = args.indir_met
    tile_id = args.tile_id
    outdir = args.outdir
    target_file = args.target_file
    conf = args.conf
    pos_pct = args.pos_pct
    neg_pct = args.neg_pct
    year = args.year
    tgt_code = args.tgt_code
    tgt_class = args.tgt_class
    nodata = args.nodata
    with_overwrite = args.with_overwrite
    with_exact_met = args.with_exact_met

    if tgt_code is None:
        tgt_code = 1

    do_parallel(tile_id, indir_met, outdir, target_file, conf,
                pos_pct, neg_pct, year, tgt_class, nodata, tgt_code, with_overwrite, with_exact_met)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()

        main()

        logger.info("all done, running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
