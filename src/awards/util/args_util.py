#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import json
import logging

from awards.common import const
from awards.util import file_util

logger = logging.getLogger(__name__)


def pretty_dict(dic):
    return json.dumps(dic, indent=2)


def parse_tiles_list_bak(tiles_list, tiles_conf):
    logger.info("input, tiles_list: %s, tiles_conf: %s" % (tiles_list, tiles_conf))
    if tiles_list is None and tiles_conf is None:
        raise ValueError("both tiles_list and tiles_conf are None!")
    if tiles_list is not None and len(tiles_list) != 0 and tiles_conf is not None:
        raise ValueError("both tiles_list (not-empty) and tiles_conf are provided!")
    if (tiles_list is None or len(tiles_list) == 0) and tiles_conf is not None:
        tiles_list = file_util.read_lines(tiles_conf)
    return tiles_list


def determine_tiles_list(tiles_list, tiles_conf):
    logger.info("parse_tiles_list, input, tiles_list: %s, tiles_conf: %s" % (tiles_list, tiles_conf))
    valid_conf = tiles_conf is not None
    valid_list = (tiles_list is not None) and (len(tiles_list) > 0)
    if valid_conf:
        if valid_list:
            raise ValueError("both tiles_list and tiles_conf are provided!")
        else:
            logger.info("parse_tiles_list, tiles_conf will be used: %s" % tiles_conf)
            tiles_list = file_util.read_lines(tiles_conf)
    else:
        if not valid_list:
            raise ValueError("both tiles_list and tiles_conf are invalid: None or Empty!")
        else:
            logger.info("parse_tiles_list, tiles_list will be used, cnt: %s" % len(tiles_list))
    return tiles_list


def add_arg_for_tiles(parser):
    """ add argument for tiles for a parser
        1. UTM tiles
        2. degree tiles
    """
    parser.add_argument("-t",
                        "--tiles_list",
                        nargs='*',
                        required=False,
                        help="tiles list")
    parser.add_argument("-cft",
                        "--tiles_conf",
                        nargs='?',
                        required=False,
                        help="tiles list conf")
    return parser


def add_arg_for_merge_csv(parser):
    parser.add_argument("--with-merge",
                        dest="with_merge",
                        action='store_true',
                        help="whether to merge csv files into one file, default is False")
    return parser


def add_arg_for_recursive(parser):
    parser.add_argument("--with-recursive",
                        dest="with_recursive",
                        action='store_true',
                        help="whether to loop in recursively for input directory, default is False")
    return parser


def add_arg_for_overwrite(parser):
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")
    return parser


def add_arg_for_delete(parser):
    parser.add_argument("--with-delete",
                        dest="with_delete",
                        action='store_true',
                        help="whether to delete all inter-mediate files, default is False")
    return parser


def add_arg_for_individual_meta(parser):
    parser.add_argument("--with-individual-meta",
                        dest="with_individual_meta",
                        action='store_true',
                        help="whether to use individual meta files for each band, default is False")
    return parser


def add_arg_for_simple_out_band(parser):
    parser.add_argument("--with-simple-out-band",
                        dest="with_simple_out_band",
                        action='store_true',
                        help="whether to use simple band name for the output files, default is False, which will "
                             "use the same band names as the input files")
    return parser


def add_arg_for_skip_no_files_comp(parser):
    parser.add_argument("--with-skip-no-files-comp",
                        dest="with_skip_no_files_comp",
                        action='store_true',
                        help="whether to skip composite interval when no files found, default: False")
    return parser


def add_arg_for_band_list(parser):
    parser.add_argument('-b',
                        '--band_list',
                        nargs='+',
                        type=str,
                        help='band_list, for example: B01 B02',
                        required=False)
    return parser


def add_arg_for_band_str_list(parser):
    parser.add_argument('-b',
                        '--band_str_list',
                        nargs='+',
                        type=str,
                        help=f'band_str_list, for example: Red, Nnir, supported values: {const.HLS_SR_BAND_STR_LIST}',
                        required=False)
    return parser


def add_arg_for_with_masked(parser):
    parser.add_argument("--with-masked",
                        dest="with_masked",
                        action='store_true',
                        help="whether to use Masked file (eg. NBAR_B10_Masked), default is False")
    return parser


def add_arg_for_with_nbar(parser):
    parser.add_argument("--with-nbar",
                        dest="with_nbar",
                        action='store_true',
                        help="whether to use NBAR, default is False")
    return parser


def add_arg_for_band_prefix_suffix(parser):
    parser.add_argument("-band_prefix",
                        "--band_prefix",
                        required=False,
                        default="",
                        help="band_prefix for band names, eg: NBAR_B08_Masked")
    parser.add_argument("-band_suffix",
                        "--band_suffix",
                        required=False,
                        default="",
                        help="band_suffix for band names, eg: NBAR_B08_Masked")
    return parser


def add_arg_for_rf_feats(parser):
    parser.add_argument("--with-only-rank",
                        dest="with_only_rank",
                        action='store_true',
                        help="whether to only use simple ranked features in descending order "
                             "in each group (bands/VIs), default is False")
    parser.add_argument("--with-only-stat",
                        dest="with_only_stat",
                        action='store_true',
                        help="whether to only use stats of features in each group (bands/VIs), default is False")
    parser.add_argument("--with-add-stat",
                        dest="with_add_stat",
                        action='store_true',
                        help="whether to additionally use stats of features in each group (bands/VIs), "
                             "default is False")
    parser.add_argument("--with-only-rank-stat",
                        dest="with_only_rank_stat",
                        action='store_true',
                        help="whether to only use simple ranked features in descending order and stats"
                             "in each group (bands/VIs), default is False")
    return parser


def determine_s2_band_list(band_list, with_nbar=False, band_prefix="", band_suffix=""):
    if with_nbar:
        logger.info("NBAR is used...")
    if band_list is None:
        if with_nbar:
            band_list = const.S2_NBAR_BAND_LIST
        else:
            band_list = const.S2_SR_LIST
    else:
        all_nbar_vis = [f"{const.NBAR_PREFIX}{vi}" for vi in const.ALL_VI_BAND_LIST]
        if with_nbar:
            for band in band_list:
                if (band not in const.S2_NBAR_BAND_LIST
                        and band not in const.S2_NBAR_VI_LIST
                        and band not in all_nbar_vis
                        and band not in const.ALL_VI_BAND_LIST):
                    raise ValueError("unknown NBAR band: %s, supported band list: %s, supported vi list: %s"
                                     % (band, const.S2_NBAR_BAND_LIST, all_nbar_vis))
        else:
            for band in band_list:
                if band not in const.S2_SR_LIST and band not in const.ALL_VI_BAND_LIST:
                    raise ValueError("unknown band: %s, supported band list: %s, supported vi list: %s"
                                     % (band, const.S2_SR_LIST, const.ALL_VI_BAND_LIST))
    if band_prefix is not None and band_prefix != "":
        band_list = [f"{band_prefix}{band}" for band in band_list]
    if band_suffix is not None and band_suffix != "":
        band_list = [f"{band}{band_suffix}" for band in band_list]
    return band_list


def simplify_sr_band_name(band_name: str):
    if const.NBAR_PREFIX in band_name:
        # NBAR_B02.tif
        simple_band = band_name.split("_")[1]
    else:
        simple_band = band_name
    return simple_band
