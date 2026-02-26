#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/12/07, 17:05:13
#
#
import sys

from awards.common import gdal_func

if __name__ == '__main__':
    filepath = sys.argv[1]
    bands = [int(i) for i in sys.argv[2::2]]
    names = sys.argv[3::2]
    gdal_func.set_band_desc(filepath, zip(bands, names))
