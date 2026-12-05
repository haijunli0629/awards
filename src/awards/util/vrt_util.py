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
        band_idx = next((idx for idx, ln in enumerate(lines) if "<VRTRasterBand" in ln), 3)
        lines[band_idx] = header + "\n"
        lines.insert(band_idx + 1, contents.format(resample_name,
                                                   get_resample(resample_name, minVal, maxVal, dtype, nodata, with_clip)) + "\n")
    with open(filename, 'w') as f:
        f.write("".join(lines))


def get_resample(name: str,
                 minVal=0,
                 maxVal=10000,
                 dtype=const.Int16,
                 nodata=const.Zero,
                 with_clip=False):
    np_dtype = "uint8" if str(dtype).lower() == "byte" else str(dtype).lower()
    methods = {
        "average":
            f"""
import numpy as np
def average(in_ar, out_ar, xoff, yoff, xsize, ysize, raster_xsize,raster_ysize, buf_radius, gt, **kwargs):
    nodata = {nodata}
    stack = np.asarray(in_ar, dtype=np.float64)
    if nodata is not None:
        valid_mask = stack != nodata
    else:
        valid_mask = np.isfinite(stack)
    cnt = np.sum(valid_mask, axis=0)
    summed = np.sum(np.where(valid_mask, stack, 0.0), axis=0)
    has_valid = cnt > 0
    avg = np.divide(summed, cnt, out=np.zeros_like(summed, dtype=np.float64), where=has_valid)
    if {with_clip}:
        avg = np.clip(avg, {minVal}, {maxVal})
    fill_val = 0 if nodata is None else nodata
    dtype = '{np_dtype}'
    if np.issubdtype(np.dtype(dtype), np.integer):
        avg = np.rint(avg)
    out = np.where(has_valid, avg, fill_val).astype(dtype)
    out_ar[:] = out
    """,

        "sum":
            f"""
import numpy as np
def sum(in_ar, out_ar, xoff, yoff, xsize, ysize, raster_xsize,raster_ysize, buf_radius, gt, **kwargs):
    nodata = {nodata}
    stack = np.asarray(in_ar, dtype=np.float64)
    if nodata is not None:
        valid_mask = stack != nodata
    else:
        valid_mask = np.isfinite(stack)
    has_valid = np.any(valid_mask, axis=0)
    summed = np.sum(np.where(valid_mask, stack, 0.0), axis=0)
    fill_val = 0 if nodata is None else nodata
    dtype = '{np_dtype}'
    if np.issubdtype(np.dtype(dtype), np.integer):
        summed = np.rint(summed)
    out = np.where(has_valid, summed, fill_val).astype(dtype)
    out_ar[:] = out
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
