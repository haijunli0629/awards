#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/03/08 10:01
#
#

import logging

import regex as re

logger = logging.getLogger(__name__)

TILE_REG = r"(?P<lon>\d+)(?P<lon_direct>[W|E])_(?P<lat>\d+)(?P<lat_direct>[N|S])"
TILE_SIDE = 4000
TILE_BUFFER = 2
PIXCEL_SIZE = 0.00025


def get_neighbors(tile, k=1):
    """
    k=1 → 3x3
    k=2 → 5x5
    """
    lon0, lon_direct, lat0, lat_direct = parse_tile(tile)

    neighbors = []
    for dlon in range(-k, k+1):
        for dlat in range(-k, k+1):
            lon = int(lon0) + dlon
            lat = int(lat0) + dlat
            name = f"{abs(lon):03d}{lon_direct}_{abs(lat):02d}{lat_direct}"
            neighbors.append(name)
    return neighbors


def get_tile_coor(tile):
    lon, lon_direct, lat, lat_direct = parse_tile(tile)
    center_x = 0
    center_y = 0
    if lon_direct == "W":
        center_x = (lon + 0.5) * -1
    else:
        center_x = lon + 0.5

    if lat_direct == "S":
        center_y = (lat + 0.5) * -1
    else:
        center_y = lat + 0.5

    ulx = center_x - 0.5 - TILE_BUFFER * PIXCEL_SIZE
    uly = center_y + 0.5 + TILE_BUFFER * PIXCEL_SIZE
    lrx = center_x + 0.5 + TILE_BUFFER * PIXCEL_SIZE
    lry = center_y - 0.5 - TILE_BUFFER * PIXCEL_SIZE
    lat_name = f"{lat}{lat_direct}"
    lon_name = f"{lon}{lon_direct}"
    return ulx, uly, lrx, lry, lat_name, lon_name


def cal_16d_intv(year, nth):
    return (year - 1980) * 23 + nth


def get_16d_ints(year):
    res = []
    for i in range(1, 24):
        res.append(cal_16d_intv(year, i))
    return res


def cal_year_id_day_from_intv(intv):
    year = 1980 + int(intv / 23 - 0.01)
    id = intv - 23 * int(intv / 23 - 0.01)
    day = id * 16 -15
    return year, id, day


def get_start_end_intvs(start_year_nth, end_year_nth):
    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_intv = cal_16d_intv(start_year, start_nth)
    end_intv = cal_16d_intv(end_year, end_nth)
    return start_intv, end_intv


def build_path(tile):
    # 103W_31N
    lon, lon_direct, lat, lat_direct = parse_tile(tile)
    return f"{lat}{lat_direct}/{tile}"


def parse_tile_ctr_coordinates(tile):
    """
    get center (lat,lon) for the tile, eg., N40W100
    """
    # Example: 'N40W100'
    lat_part = tile[:3]
    lon_part = tile[3:]

    # Parse latitude
    lat_deg = int(lat_part[1:])
    if lat_part[0] == 'S':
        lat = -lat_deg
    else:
        lat = lat_deg

    # Parse longitude
    lon_deg = int(lon_part[1:])
    if lon_part[0] == 'W':
        lon = -lon_deg
    else:
        lon = lon_deg

    # Compute center coordinates
    center_lat = lat + 0.5
    center_lon = lon + 0.5

    return center_lon, center_lat


def cal_year_id_day_from_intv(intv):
    year = 1980 + int(intv / 23 - 0.01)
    id = intv - 23 * int(intv / 23 - 0.01)
    day = id * 16 -15
    return year, id, day


def get_start_end_intvs(start_year_nth, end_year_nth):
    start_year = int(start_year_nth.split(".")[0])
    start_nth = int(start_year_nth.split(".")[1])
    end_year = int(end_year_nth.split(".")[0])
    end_nth = int(end_year_nth.split(".")[1])
    start_intv = cal_16d_intv(start_year, start_nth)
    end_intv = cal_16d_intv(end_year, end_nth)
    return start_intv, end_intv


def parse_tile(tile):
    # 100W_40N
    res = re.search(TILE_REG, tile)
    lon = res.group("lon")
    lon_direct = res.group("lon_direct")
    lat = res.group("lat")
    lat_direct = res.group("lat_direct")
    return lon, lon_direct, lat, lat_direct


def build_path(tile):
    # 103W_31N
    lon, lon_direct, lat, lat_direct = parse_tile(tile)
    return f"{lat}{lat_direct}/{tile}"


