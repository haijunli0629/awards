#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import argparse
import logging
import sys
from typing import List

from osgeo import gdal

from awards.common import const

logger = logging.getLogger(__name__)
gdal.UseExceptions()

"""
This module provides an API for merging multiple images.
It extracts needed information and projects images onto mercator
projection.

thanks to: https://github.com/aerospaceresearch/DirectDemod/blob/Vladyslav_dev/directdemod/constants.py
@see https://gis.stackexchange.com/questions/324602/averaging-overlapping-rasters-with-gdal
"""
"""
This module provides an API for merging multiple images.
It extracts needed information and projects images onto mercator
projection.
"""

OVERLAP_FNS = ["average", "sum"]


def add_pixel_fn(filename: str, resample_name: str,
                 minVal=0,
                 maxVal=10000,
                 dtype=const.Int16,
                 gdal_dtype=gdal.GDT_Int16,
                 nodata=const.Zero,
                 with_clip=False):
    """inserts pixel-function into vrt file named 'filename'
    Args:
        filename (:obj:`string`): name of file, into which the function will be inserted
        resample_name (:obj:`string`): name of resampling method
    """

    gdal_dtype_name = gdal.GetDataTypeName(gdal_dtype)  # convert type code to type name
    header = """  <VRTRasterBand dataType="{0}" band="1" subClass="VRTDerivedRasterBand">""".format(gdal_dtype_name)
    contents = """
    <PixelFunctionType>{0}</PixelFunctionType>
    <PixelFunctionLanguage>Python</PixelFunctionLanguage>
    <PixelFunctionCode><![CDATA[{1}]]>
    </PixelFunctionCode>"""

    logger.debug("dtype: %s, gdal_dtype: %s, gdal_dtype_name: %s, header: %s" %
                 (dtype, gdal_dtype, gdal_dtype_name, header))

    with open(filename, 'r') as f:
        lines = f.readlines()
        if len(lines) == 0:
            raise ValueError("no lines in file: %s" % filename)
        lines[3] = header  # FIX ME: 3 is a hand constant
        lines.insert(4, contents.format(resample_name,
                                        get_resample(resample_name, minVal, maxVal, dtype, nodata, with_clip)))
    with open(filename, 'w') as f:
        f.write("".join(lines))


def get_resample(name: str,
                 minVal=0,
                 maxVal=10000,
                 dtype=const.Int16,
                 nodata=const.Zero,
                 with_clip=False):
    methods = {
        "average":
            f"""
import numpy as np
def average(in_ar, out_ar, xoff, yoff, xsize, ysize, raster_xsize,raster_ysize, buf_radius, gt, **kwargs):
    div = np.zeros(in_ar[0].shape)
    nodata = {nodata}
    for i in range(len(in_ar)):
        div += (in_ar[i] != nodata)
    div[div == 0] = 1   # divide by zero, set as 1

    #  mask out nodata values, then do average calculation
    valid_ar = np.ma.masked_equal(in_ar, nodata)
    
    dtype='{dtype.lower()}'
    y = np.sum(valid_ar, axis = 0)
    y = y / div
    arr = np.array(y, dtype=dtype)
    if {with_clip}:
        np.clip(arr, {minVal}, {maxVal}, out = out_ar)
    else:
        out_ar[:] = arr
    """,

        "sum":
            f"""
import numpy as np
import numpy
def sum(in_ar, out_ar, xoff, yoff, xsize, ysize, raster_xsize,raster_ysize, buf_radius, gt, **kwargs):
    nodata = {nodata}
    #  mask out nodata values, then do sum calculation
    valid_ar = np.ma.masked_equal(in_ar, nodata)

    dtype='{dtype.lower()}'
    y = np.sum(valid_ar, axis=0)
    arr = np.array(y, dtype=dtype)
    out_ar[:] = arr
            """
    }
    """retrieves code for resampling method
    Args:
        name (:obj:`string`): name of resampling method
    Returns:
        method :obj:`string`: code of resample method
    """

    # the indent must be like the following codes

    if name not in methods:
        raise ValueError("ERROR: Unrecognized resampling method (see documentation): '{}'.".format(name))

    return methods[name]


def merge(files: List[str], output_file: str, resample: str = "average"):
    """merges list of files using specific resample method for overlapping parts
    Args:
        files (:obj:`list[string]`): list of files to merge
        output_file (:obj:`string`): name of output file
        resample (:obj:`string`): name of resampling method
    """

    # build_vrt(constants.TEMP_VRT_FILE, files, resample)

    gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', 'YES')

    # gdal.Translate(destName=output_file, srcDS=constants.TEMP_VRT_FILE)

    gdal.SetConfigOption('GDAL_VRT_ENABLE_PYTHON', None)

    # if os.path.isfile(constants.TEMP_VRT_FILE):
    #     os.remove(constants.TEMP_VRT_FILE)


#

def main() -> None:
    """CLI interface for satellite image merger"""

    parser = argparse.ArgumentParser(description="Merger option parser")
    parser.add_argument("-f",
                        "--files",
                        required=True,
                        help="List of files to merge",
                        nargs="+")
    parser.add_argument("-o",
                        "--output",
                        required=True,
                        help="Name of output file")
    parser.add_argument("-r",
                        "--resample",
                        required=False,
                        help="Resample algorithm",
                        default="average")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))

    if args.files is None:
        raise ValueError("ERROR: No input files passed.")

    if len(args.files) == 1:
        raise ValueError(
            "ERROR: Merger takes at least 2 files, but 1 was given: {0}".
                format(args.files[0]))

    merge(args.files, output_file=args.output, resample=args.resample)


if __name__ == '__main__':
    main()
