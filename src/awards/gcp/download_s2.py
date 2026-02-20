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
import sys
from datetime import datetime

from awards.common import const, func
from awards.util import args_util, esa_util, file_util, gcp_util
from awards.util.rs_file_util import S2SafeDirUtil

logger = logging.getLogger(__name__)


def download_scene_list(scene_list, outdir, overwrite, parallel):
    begin_time = datetime.now()
    cnt = len(scene_list)
    if cnt == 0:
        logger.warning("no available scenes found.")
        return

    i = 0
    func.mkdir(outdir)
    skip_cnt = 0
    download_cnt = 0
    for scene in scene_list:
        i += 1
        logger.info("%s/%s, %s" % (i, cnt, scene.product_id))
        safe_tile = gcp_util.parse_safe_name_from_gs_url(scene.base_url)
        utm_tile = S2SafeDirUtil.parse_tile(safe_tile)
        tile_outdir = "%s/%s" % (outdir, utm_tile)
        safe_dir = "%s/%s" % (tile_outdir, safe_tile)
        if not overwrite and file_util.exists(safe_dir):
            flags = file_util.list_files(safe_dir, suffix=const.SUFFIX_DOWNLOAD_SUCCESS, recursive=False)
            if len(flags) > 0:
                logger.warning("SAFE (%s) already downloaded, latest flag (%s), skip." %
                               (safe_tile, flags[-1]))
                skip_cnt += 1
                continue

        download_cnt += 1

        # gcp to copy, for Punjab 2019
        # file_util.mkdir(tile_outdir)
        # gcp_util.download_s2_by_gsutil_cp(scene, tile_outdir, overwrite)
        #

        # if we use gsutil rsync to ignore R60m dir
        file_util.mkdir(safe_dir)
        # gcp_util.download_s2_by_gsutil_cp(scene, tile_outdir, overwrite, parallel)
        gcp_util.download_s2_by_gsutil_rsync(scene, safe_dir, overwrite, parallel)

        flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DOWNLOAD_SUCCESS)
        logger.info("download done, %s" % flag_file)

    logger.info("cnt: %s, download_cnt: %s, skip_cnt: %s, running_time: %s" %
                (cnt, download_cnt, skip_cnt, datetime.now() - begin_time))


def download_scene_list_with_check_esa(scene_list, outdir, overwrite, parallel, username="", pwd=""):
    begin_time = datetime.now()
    cnt = len(scene_list)
    if cnt == 0:
        logger.warning("no available scenes found.")
        return

    i = 0
    func.mkdir(outdir)
    skip_cnt = 0
    download_cnt = 0
    for scene in scene_list:
        i += 1
        logger.info("%s/%s, %s" % (i, cnt, scene.product_id))
        safe_tile = gcp_util.parse_safe_name_from_gs_url(scene.base_url)
        utm_tile = S2SafeDirUtil.parse_tile(safe_tile)
        tile_outdir = "%s/%s" % (outdir, utm_tile)
        safe_dir = "%s/%s" % (tile_outdir, safe_tile)
        if not overwrite and file_util.exists(safe_dir):
            flags = file_util.list_files(safe_dir, suffix=const.SUFFIX_DOWNLOAD_SUCCESS, recursive=False)
            if len(flags) > 0:
                logger.warning("SAFE (%s) already downloaded, latest flag (%s), skip." %
                               (safe_tile, flags[-1]))
                skip_cnt += 1
                continue
        try:
            is_on_esa = esa_util.is_safe_released_on_esa(safe_tile, username, pwd)
        except Exception as e:
            logger.error(f"query error on esa: {safe_tile}, skip...")
            logger.exception(e)
            continue

        # is_on_esa = esa_util.is_safe_released_on_esa(safe_tile)
        # tmp when esa api 503 error
        # is_on_esa = True
        if is_on_esa:
            download_cnt += 1

            # gcp to copy, for Punjab 2019
            # file_util.mkdir(tile_outdir)
            # gcp_util.download_s2_by_gsutil_cp(scene, tile_outdir, overwrite)
            #

            # if we use gsutil rsync to ignore R60m dir
            file_util.mkdir(safe_dir)
            gcp_util.download_s2_by_gsutil_rsync(scene, safe_dir, overwrite, parallel)

            flag_file = file_util.touch_newest_flag(safe_dir, const.SUFFIX_DOWNLOAD_SUCCESS)
            logger.info("download done, %s" % flag_file)
        else:
            skip_cnt += 1
            logger.warning("skip_cnt: %s, safe tile (%s) is not release on ESA, skip." % (skip_cnt, safe_tile))

    logger.info("cnt: %s, download_cnt: %s, skip_cnt: %s, running_time: %s" %
                (cnt, download_cnt, skip_cnt, datetime.now() - begin_time))


def do(gcp_key_json, gcp_project, start, end, tiles, cloud, level, outdir, overwrite=False, orbit='', parallel=True):
    scene_list = gcp_util.query_s2(gcp_key_json, gcp_project, start, end, tiles, cloud, level, orbit)
    download_scene_list(scene_list, outdir, overwrite, parallel)
    # download_scene_list_with_check_esa(scene_list, outdir, overwrite, parallel)


def main():
    parser = argparse.ArgumentParser(description="download S2 from Google Cloud Platform, save to data dir based on "
                                                 "tile name")
    args_util.add_arg_for_tiles(parser)
    parser.add_argument("-gcp_key_json",
                        "--gcp_key_json",
                        required=True,
                        help="gcp_key_json file path")
    parser.add_argument("-gcp_project",
                        "--gcp_project",
                        required=True,
                        help="gcp_project name")
    parser.add_argument("-start",
                        "--start_date",
                        required=True,
                        help="start date")
    parser.add_argument("-end",
                        "--end_date",
                        required=True,
                        help="end date")
    parser.add_argument("-o",
                        "--outdir",
                        required=True,
                        help="output directory")
    parser.add_argument("-l",
                        "--level",
                        required=False,
                        type=int,
                        help="product level, 1 - L1C (default), 2 - L2A")
    parser.add_argument("-cloud",
                        "--cloud_cover",
                        required=False,
                        type=float,
                        help="cloud cover threshold, default 100.0")
    parser.add_argument("-orbit",
                        "--orbit",
                        nargs='?',
                        required=False,
                        help="relative orbit number, default None")
    parser.add_argument("--overwrite",
                        dest="overwrite",
                        action='store_true',
                        help="whether to overwrite the existing files")
    parser.add_argument("--non-parallel",
                        dest="parallel",
                        action='store_false',
                        help="run in non-parallel model")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    gcp_key_json = args.gcp_key_json
    gcp_project = args.gcp_project
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    start_date = args.start_date
    end_date = args.end_date
    outdir = args.outdir
    level = args.level
    cloud_cover = args.cloud_cover
    overwrite = args.overwrite
    orbit = args.orbit
    parallel = args.parallel

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)
    do(gcp_key_json, gcp_project, start_date, end_date, tiles_list, 
       cloud_cover, level, outdir, overwrite, orbit, parallel)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
