#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2022/09/24 09:49
#
#

import logging

from awards.common import const
from awards.common.const import Sensor
from awards.util.rs_file_util import HlsDirUtil

logger = logging.getLogger(__name__)


class HlsDir:

    def __init__(self, path, dir_name, sensor: Sensor, bands, outpath=None):
        self.path = path
        self.dir_name = dir_name
        self.sensor = sensor
        self.bands = bands
        self.outpath = outpath

    def __repr__(self):
        return f"HlsDir(path={self.path}, dir_name={self.dir_name}, sensor={self.sensor}, bands={self.bands}, " \
               f"outpath={self.outpath}"

    def __str__(self):
        return f"HlsDir(path={self.path}, dir_name={self.dir_name}, sensor={self.sensor}, bands={self.bands}, " \
               f"outpath={self.outpath}"

    @staticmethod
    def determine_bands(sensor: Sensor):
        if sensor == Sensor.L30:
            bands = const.HLS_L30_ALL_BANDS
        elif sensor == Sensor.S30:
            bands = const.HLS_S30_ALL_BANDS
        else:
            raise ValueError(f"unknown sensor: {sensor} in [{Sensor._member_names_}], return...")
        return bands

    @staticmethod
    def determine_sensor(path):
        sensor_str = HlsDirUtil.parse_sensor(path)
        return Sensor(sensor_str)
