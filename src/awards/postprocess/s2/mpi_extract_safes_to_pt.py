#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#
#

import argparse
import logging
import os
import sys
import tempfile
from datetime import datetime

from mpi4py import MPI
from mpi4py.util import pkl5

from awards.common import const
from awards.postprocess.core import extract_rasters_to_pt_shp
from awards.util import args_util, data_util, file_util, mpi_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)

comm = pkl5.Intracomm(MPI.COMM_WORLD)
rank = comm.Get_rank()
rank_size = comm.Get_size()
pname = MPI.Get_processor_name()
ROOT = 0
logger.info("rank: %s/%s, pname: %s" % (rank, rank_size, pname))

def run_batch(dirs, resolution, band_list, shp, id_field, out_csv):
    if id_field is None or id_field == "":
        id_field = extract_rasters_to_pt_shp.FIELD_FID
    cnt = len(dirs)
    all_band_files = []
    for band in band_list:
        i = 0
        for safe_dir in dirs:
            i += 1
            logger.info("rank: %s, band: %s, safe: %s/%s, %s" % (rank, band, i, cnt, safe_dir))
            subdir = next(os.walk(safe_dir + "/GRANULE"))[1][0]
            indir = "{0}/GRANULE/{1}/IMG_DATA/R{2}".format(safe_dir, subdir, resolution)
            prefix = S2SafeDirUtil.get_s2_filename_prefix_in_tile_dir(indir, suffix=f"_AOT_{resolution}.jp2")
            outdir = indir + "/out"
            band_tif = "{0}/{1}_{2}_{3}.tif".format(outdir, prefix, band, resolution)
            if not file_util.exists(band_tif):
                raise ValueError("band file (%s) not found in dir (%s)" % (band_tif, indir))
            all_band_files.append(band_tif)
    all_band_files = sorted(all_band_files)
    df = extract_rasters_to_pt_shp.extract_to_pt(all_band_files, shp, id_field)
    dirname, basename = os.path.split(out_csv)
    file_util.mkdir(dirname)
    tmp_out_csv = tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                              suffix=const.SUFFIX_CSVTMP, dir=dirname).name
    df.to_csv(tmp_out_csv, index=False, header=True, sep=',', float_format='%.3f')

    # gathers data in root rank, send data as a tuple
    send_obj = (rank, tmp_out_csv)
    _gather_and_write(send_obj, ROOT, id_field, out_csv)


def _gather_and_write(send_obj, root, id_column, out_csv):
    recv_obj = comm.gather(send_obj, root=root)
    if rank == root:
        logger.info("rank %s, sum up gathered statistics" % rank)
        if len(recv_obj) == 0:
            logger.error("no recv_obj found.")
            return
        count = 0
        tuple_list = []
        for a_tup in recv_obj:
            tuple_list.append(a_tup)
            count += 1

        if count != rank_size:
            logger.error("count (%s) != rank_size (%s)" % (count, rank_size))

        # sort by rank
        tuple_list.sort(key=lambda tup: tup[0])
        rank_list = [i[0] for i in tuple_list]
        csv_list = [i[1] for i in tuple_list]
        logger.debug("com_rank_list: %s" % rank_list)
        logger.info("merge_csv_on_column (%s), out_csv: %s" % (id_column, out_csv))
        data_util.merge_csv_on_column(csv_list, id_column, out_csv)
        logger.info("removing tmp_out_csv in ranks...")
        for csv in csv_list:
            file_util.rmdir(csv)


def do_parallel(dirs, resolution, band_list, shp, id_field, out_csv):
    total_cnt = len(dirs)  # number of batches
    cur_dirs = mpi_util.cal_sub_arr_in_rank(total_cnt, rank_size, rank, dirs)
    run_batch(cur_dirs, resolution, band_list, shp, id_field, out_csv)


def main():
    parser = argparse.ArgumentParser(description="extract rasters in safes to points in shapefile")
    parser.add_argument("-i",
                        "--indir_list",
                        nargs='+',
                        required=True,
                        help="input dirs list of SAFE directory")
    parser.add_argument("-r",
                        "--resolution",
                        required=True,
                        help="resolution, for example: 60m")
    parser.add_argument("-s",
                        "--shp",
                        required=True,
                        help="point shapefile")
    parser.add_argument("-id_field",
                        "--id_field",
                        required=False,
                        help="id field in point shapefile, default: FID in the feature")
    parser.add_argument("-out_csv",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    args_util.add_arg_for_band_list(parser)
    args_util.add_arg_for_with_nbar(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    indir_list = args.indir_list
    resolution = args.resolution
    band_list = args.band_list
    shp = args.shp
    id_field = args.id_field
    out_csv = args.out_csv
    with_nbar = args.with_nbar

    band_list = args_util.determine_s2_band_list(band_list, with_nbar)
    band_list = band_list + const.VI_BAND_LIST  # + const.DEM_BAND_LIST
    do_parallel(indir_list, resolution, band_list, shp, id_field, out_csv)


if __name__ == '__main__':
    try:
        logger.info("mpi_extract_timeseries_raster_to_pt starting...")
        begin_time = datetime.now()
        main()

        logger.info("mpi_extract_timeseries_raster_to_pt all done. running_time: %s" % (datetime.now() - begin_time))
        logger.info(f"{rank}/{rank_size}, exit...")
        
    except Exception as e:
        logger.exception(e)
        exit(-1)
