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

from awards.util import args_util, gcp_util

logger = logging.getLogger(__name__)


def do(gcp_key_json, gcp_project, start, end, tiles, cloud, level, orbit=''):
    scene_list = gcp_util.query_s2(gcp_key_json, gcp_project, start, end, tiles, cloud, level, orbit)
    cnt = len(scene_list)
    if cnt == 0:
        logger.warning("no available scenes found.")
        return

    i = 0
    for scene in scene_list:
        i += 1
        logger.info("%s/%s, %s" % (i, cnt, scene.product_id))


def main():
    parser = argparse.ArgumentParser(description="download S2 from Google Cloud Platform")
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
                        const='',
                        required=False,
                        help="relative orbit number, default None")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    gcp_key_json = args.gcp_key_json
    gcp_project = args.gcp_project
    tiles_list = args.tiles_list
    tiles_conf = args.tiles_conf
    start_date = args.start_date
    end_date = args.end_date
    level = args.level
    cloud_cover = args.cloud_cover
    orbit = args.orbit

    tiles_list = args_util.determine_tiles_list(tiles_list, tiles_conf)

    do(gcp_key_json, gcp_project, start_date, end_date, tiles_list, cloud_cover, level, orbit)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
