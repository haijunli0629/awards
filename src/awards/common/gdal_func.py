#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#

import logging
import os
import shutil
import tempfile

import numpy as np
from osgeo import gdal, gdal_array, ogr, osr

from awards.basic_process import gen_overview
from awards.common import const
from awards.util import file_util, nb_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()


class ImgBasicInfo:
    def __init__(self, file, width=None, height=None, geos=None, proj=None, gdal_dtype=None, dtype=None, nodata=None,
                 gdal_dtype_name=None):
        logger.debug(f"ImgBasicInfo ini, file: {file}")
        if file is not None:
            ds = gdal.Open(file)
            srcband = ds.GetRasterBand(1)
            gdal_dtype = srcband.DataType
            gdal_dtype_name = gdal.GetDataTypeName(gdal_dtype)  # convert type code to type name
            nodata = srcband.GetNoDataValue()
            dtype = gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype)
            width = ds.RasterXSize
            height = ds.RasterYSize
            geos = ds.GetGeoTransform()
            proj = ds.GetProjection()
            ds = None
        if width is None or height is None:
            size = None
        else:
            size = width * height
        self.width = width
        self.height = height
        self.dim = (self.width, self.height)
        self.size = size
        self.geos = geos
        self.proj = proj
        self.gdal_dtype = gdal_dtype
        self.dtype = dtype
        self.nodata = nodata
        self.gdal_dtype_name = gdal_dtype_name

    def __repr__(self):
        return "ImgBasicInfo(width=%s, height=%s, size=%s, geos=%s, proj=%s, gdal_dtype=%s, dtype=%s, )" % \
            (self.width, self.height, self.size, self.geos, self.proj, self.gdal_dtype, self.dtype)

    def __str__(self):
        return "ImgBasicInfo(width=%s, height=%s, size=%s, geos=%s, proj=%s, gdal_dtype=%s, dtype=%s, )" % \
            (self.width, self.height, self.size, self.geos, self.proj, self.gdal_dtype, self.dtype)


def convert_to_tif(infile, outfile, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return

    file_util.mkdir_for_file(outfile)
    co = ["BIGTIFF=YES", "COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    options = gdal.TranslateOptions(format="GTiff", creationOptions=co)
    gdal.Translate(srcDS=infile, destName=outfile, options=options)


def build_overview(infile):
    ds = gdal.Open(infile, 0)
    gdal.SetConfigOption('COMPRESS_OVERVIEW', 'DEFLATE')
    gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')  # supported in GDAL-3.3.0
    ds.BuildOverviews('NEAREST', [4, 8, 16, 32], gdal.TermProgress_nocb)


def get_extent_coordinates(infile):
    ds = gdal.Open(infile)
    return get_extent_coordinates_by_ds(ds)


def get_extent_coordinates_by_ds(ds):
    ulx, xres, xskew, uly, yskew, yres = ds.GetGeoTransform()
    lrx = ulx + (ds.RasterXSize * xres)
    lry = uly + (ds.RasterYSize * yres)
    ds = None
    # xmin ymin xmax ymax
    return ulx, lry, lrx, uly


def get_center_coordinates_by_ds(ds):
    ulx, lry, lrx, uly = get_extent_coordinates_by_ds(ds)
    center_x = (ulx + lrx) / 2
    center_y = (lry + uly) / 2
    return center_x, center_y


def get_center_latlon(infile):
    # get the existing coordinate system
    ds = gdal.Open(infile)
    old_cs = osr.SpatialReference()
    old_cs.ImportFromWkt(ds.GetProjectionRef())

    # create the new coordinate system
    wgs84_wkt = """
    GEOGCS["WGS 84",
        DATUM["WGS_1984",
            SPHEROID["WGS 84",6378137,298.257223563,
                AUTHORITY["EPSG","7030"]],
            AUTHORITY["EPSG","6326"]],
        PRIMEM["Greenwich",0,
            AUTHORITY["EPSG","8901"]],
        UNIT["degree",0.01745329251994328,
            AUTHORITY["EPSG","9122"]],
        AUTHORITY["EPSG","4326"]]"""
    new_cs = osr.SpatialReference()
    new_cs.ImportFromWkt(wgs84_wkt)

    # create a transform object to convert between coordinate systems
    transform = osr.CoordinateTransformation(old_cs, new_cs)

    center_x, center_y = get_center_coordinates_by_ds(ds)
    lat, long, _ = transform.TransformPoint(center_x, center_y)
    return lat, long


def get_extent_coordinates_shp(shapefile):
    inDriver = ogr.GetDriverByName("ESRI Shapefile")
    inDataSource = inDriver.Open(shapefile, 1)
    inLayers = inDataSource.GetLayer()
    xmins = []
    xmaxs = []
    ymins = []
    ymaxs = []
    for feature in inLayers:
        # (125.99986111111112, 126.99986111111112, 46.00013888888889, 47.00013888888889)
        xmin, xmax, ymin, ymax = feature.GetGeometryRef().GetEnvelope()
        xmins.append(xmin)
        xmaxs.append(xmax)
        ymins.append(ymin)
        ymaxs.append(ymax)
    return min(xmins), min(ymins), max(xmaxs), max(ymaxs)


def get_pixel_coordinates(ds, col_idx, row_idx):
    # xoffset, px_w, rot1, yoffset, px_h, rot2 = ds.GetGeoTransform()
    xoffset, px_w, rot1, yoffset, rot2, px_h = ds.GetGeoTransform()

    x = col_idx
    y = row_idx
    # supposing x and y are your pixel coordinate this
    # is how to get the coordinate in space.
    # upper-left corner
    posX = px_w * x + rot1 * y + xoffset
    posY = rot2 * x + px_h * y + yoffset

    # shift to the center of the pixel
    # posX += px_w / 2.0
    # posY += px_h / 2.0
    return posX, posY


def get_pixel_coordinates_by_geos(geos, col_idx, row_idx):
    xoffset, px_w, rot1, yoffset, rot2, px_h = geos

    x = col_idx
    y = row_idx
    # supposing x and y are your pixel coordinate this
    # is how to get the coordinate in space.
    # upper-left corner
    posX = px_w * x + rot1 * y + xoffset
    posY = rot2 * x + px_h * y + yoffset

    # shift to the center of the pixel
    posX += px_w / 2.0
    posY += px_h / 2.0
    return posX, posY


def getBandGdalType(ds, bandIndex):
    band = ds.GetRasterBand(bandIndex)
    dataType = band.DataType
    return dataType


def getBandDType(ds, bandIndex):
    gdal_dtype = getBandGdalType(ds, bandIndex)
    dtype = gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype)
    return dtype


def readDs2Arr(ds, bandIndex=1, xoff=0, yoff=0, xsize=None, ysize=None):
    band = ds.GetRasterBand(bandIndex)
    arr = band.ReadAsArray(xoff=xoff, yoff=yoff, win_xsize=xsize, win_ysize=ysize)
    return arr


def readDs2Arr1D(ds, bandIndex=1, xoff=0, yoff=0, xsize=None, ysize=None):
    arr = readDs2Arr(ds, bandIndex, xoff=xoff, yoff=yoff, xsize=xsize, ysize=ysize)
    arr_1d = arr.flatten()  # reshape array to 1d
    return arr_1d


def readFile2Arr(filepath, bandIndex=1, xoff=0, yoff=0, xsize=None, ysize=None):
    ds = gdal.Open(filepath)
    if ds is None:
        logger.error("dataset is None, filepath: %s, bandIndex: %s" % (filepath, bandIndex))
        return
    return readDs2Arr(ds, bandIndex, xoff, yoff, xsize, ysize)


def readFile2Arr1d(filepath, bandIndex=1, xoff=0, yoff=0, xsize=None, ysize=None):
    ds = gdal.Open(filepath)
    if ds is None:
        logger.error("dataset is None, filepath: %s, bandIndex: %s" % (filepath, bandIndex))
        return
    return readDs2Arr1D(ds, bandIndex, xoff, yoff, xsize, ysize)


def writeNoDataArr2Tif(reference_file, outfile, gdal_dtype=None, noData=None):
    info = ImgBasicInfo(reference_file)
    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    if noData is None:
        noData = info.nodata
    fill_val = 0 if noData is None else noData
    width = info.width
    height = info.height
    geos = info.geos
    proj = info.proj
    arr_out = np.full((height, width), fill_val, dtype=gdal_array.GDALTypeCodeToNumericTypeCode(gdal_dtype))
    writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj)


def writeConstValArr2Tif(reference_file, outfile, gdal_dtype=None, const_val=0, noData=None):
    info = ImgBasicInfo(reference_file)
    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    if noData is None:
        noData = info.nodata
    width = info.width
    height = info.height
    geos = info.geos
    proj = info.proj
    arr_out = np.full((height, width), const_val)
    writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj)


def writeArr2TifWithRefFileGeos(reference_file, outfile, arr1d, height=None, width=None, gdal_dtype=None, noData=None,
                                geos=None, proj=None, tiled=True, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip...")
        return
    ds = gdal.Open(reference_file)
    if ds is None:
        logger.error("dataset is None, filepath: %s" % reference_file)
        return
    ds = None
    info = ImgBasicInfo(reference_file)
    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    if height is None:
        height = info.height
    if width is None:
        width = info.width
    if noData is None:
        noData = info.nodata
    if geos is None:
        geos = info.geos
    if proj is None:
        proj = info.proj

    size = len(arr1d)
    if len(arr1d) != width * height:
        raise ValueError("arr1d size (%s) not equal to height (%s) and width (%s)" %
                         (size, height, width))
    arr_out = np.reshape(arr1d, (height, width))  # np.full((height, width), noData)
    writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)
    # writeArr2Tif_direct(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)


def writeArr2TifWithRefFile(reference_file, outfile, arr1d, height=None, width=None, gdal_dtype=None, noData=None,
                            tiled=True, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip...")
        return
    ds = gdal.Open(reference_file)
    if ds is None:
        logger.error("dataset is None, filepath: %s" % reference_file)
        return
    ds = None
    info = ImgBasicInfo(reference_file)
    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    if height is None:
        height = info.height
    if width is None:
        width = info.width
    if noData is None:
        noData = info.nodata
    geos = info.geos
    proj = info.proj
    size = len(arr1d)
    if len(arr1d) != width * height:
        raise ValueError("arr1d size (%s) not equal to height (%s) and width (%s)" %
                         (size, height, width))
    arr_out = np.reshape(arr1d, (height, width))  # np.full((height, width), noData)
    writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)
    # writeArr2Tif_direct(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)


def writeArr2TifWithInfo(info: ImgBasicInfo, outfile, arr1d, height=None, width=None, gdal_dtype=None, noData=None,
                         tiled=True, with_overwrite=False):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile ({outfile}) exists, skip...")
        return
    if gdal_dtype is None:
        gdal_dtype = info.gdal_dtype
    if height is None:
        height = info.height
    if width is None:
        width = info.width
    if noData is None:
        noData = info.nodata
    geos = info.geos
    proj = info.proj
    size = len(arr1d)
    if len(arr1d) != width * height:
        raise ValueError("arr1d size (%s) not equal to height (%s) and width (%s)" %
                         (size, height, width))
    arr_out = np.reshape(arr1d, (height, width))  # np.full((height, width), noData)
    writeArr2Tif(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)
    # writeArr2Tif_direct(outfile, arr_out, 1, noData, gdal_dtype, geos, proj, tiled)


def writeArr2Tif(outfile, arr_out_2d, bandIndex, noData, gdal_dtype, geos, proj, tiled=True):
    """ write to temporary file, then copy to outfile """
    dirname, basename = os.path.split(outfile)
    file_util.mkdir(dirname)

    driver = gdal.GetDriverByName("GTiff")
    [rows, cols] = arr_out_2d.shape
    # Note: cols -> xsize, rows -> ysize
    if tiled:
        options = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    else:
        options = ["COMPRESS=LZW"]

    outDs = driver.Create(outfile, cols, rows, bandIndex, gdal_dtype, options=options)
    outDs.SetGeoTransform(geos)  ##sets same geotransform as input
    outDs.SetProjection(proj)  ##sets same projection as input
    outDs.GetRasterBand(bandIndex).WriteArray(arr_out_2d)
    if noData is not None:
        outDs.GetRasterBand(bandIndex).SetNoDataValue(noData)  ##if you want these values transparent
    outDs.FlushCache()  ##saves to disk!!
    outDs = None


def writeArr2TifWithTmp(outfile, arr_out_2d, bandIndex, noData, gdal_dtype, geos, proj, tiled=True):
    """ write to temporary file, then copy to outfile """
    dirname, basename = os.path.split(outfile)
    file_util.mkdir(dirname)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
        tmp_path = fp.name
        driver = gdal.GetDriverByName("GTiff")
        [rows, cols] = arr_out_2d.shape
        # Note: cols -> xsize, rows -> ysize
        if tiled:
            options = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        else:
            options = ["COMPRESS=LZW"]

        outDs = driver.Create(tmp_path, cols, rows, bandIndex, gdal_dtype, options=options)
        outDs.SetGeoTransform(geos)  ##sets same geotransform as input
        outDs.SetProjection(proj)  ##sets same projection as input
        outDs.GetRasterBand(bandIndex).WriteArray(arr_out_2d)
        if noData is not None:
            outDs.GetRasterBand(bandIndex).SetNoDataValue(noData)  ##if you want these values transparent
        outDs.FlushCache()  ##saves to disk!!
        outDs = None
        shutil.copy(tmp_path, outfile)
        os.chmod(outfile, 0o644)

        # # on windows platform:
        # # https://stackoverflow.com/questions/23212435/permission-denied-to-write-to-my-temporary-file
        # fp.close()
        # os.unlink(fp.name)


def writeArr2TifInBlockWithTmp(outfile, bandIndex, noData, gdalDataType, geoTrans, proj,
                               width, height, xoffs, yoffs, arr2ds,
                               tiled=False):
    """ write to temporary file, then copy to outfile """
    cnt = len(xoffs)
    if len(yoffs) != cnt or len(arr2ds) != cnt:
        raise ValueError("length of xoffs (%s) and yoffs (%s) and arr2ds (%s) are not equal" %
                         (len(xoffs), len(yoffs), len(arr2ds)))
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_TIFTMP, dir=const.TMP_DIR) as fp:
        tmp_path = fp.name
        driver = gdal.GetDriverByName("GTiff")
        # [rows, cols] = arr_out.shape
        # Note: cols -> xsize, rows -> ysize
        if tiled:
            options = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        else:
            options = ["COMPRESS=LZW"]
        outDs = driver.Create(tmp_path, width, height, bandIndex, gdalDataType,
                              options=options)
        outDs.SetGeoTransform(geoTrans)  ##sets same geotransform as input
        outDs.SetProjection(proj)  ##sets same projection as input
        outband = outDs.GetRasterBand(bandIndex)

        for i in range(cnt):
            outband.WriteArray(array=arr2ds[i], xoff=xoffs[i], yoff=yoffs[i])

        outDs.GetRasterBand(bandIndex).SetNoDataValue(noData)  ##if you want these values transparent
        outDs.FlushCache()  ##saves to disk!!
        outDs = None
        shutil.copy(tmp_path, outfile)
        os.chmod(outfile, 0o644)


def writeArr2TifInBlock(outfile, bandIndex, noData, gdalDataType, geoTrans, proj,
                        width, height, xoffs, yoffs, arr2ds,
                        tiled=False):
    """ write to temporary file, then copy to outfile """
    cnt = len(xoffs)
    if len(yoffs) != cnt or len(arr2ds) != cnt:
        raise ValueError("length of xoffs (%s) and yoffs (%s) and arr2ds (%s) are not equal" %
                         (len(xoffs), len(yoffs), len(arr2ds)))

    driver = gdal.GetDriverByName("GTiff")
    # [rows, cols] = arr_out.shape
    # Note: cols -> xsize, rows -> ysize
    if tiled:
        options = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
    else:
        options = ["COMPRESS=LZW"]
    outDs = driver.Create(outfile, width, height, bandIndex, gdalDataType, options=options)
    outDs.SetGeoTransform(geoTrans)  ##sets same geotransform as input
    outDs.SetProjection(proj)  ##sets same projection as input
    outband = outDs.GetRasterBand(bandIndex)

    for i in range(cnt):
        outband.WriteArray(array=arr2ds[i], xoff=xoffs[i], yoff=yoffs[i])

    outDs.GetRasterBand(bandIndex).SetNoDataValue(noData)  ##if you want these values transparent
    outDs.FlushCache()  ##saves to disk!!
    outDs = None


def get_min_max(filepath, band_idx=1):
    logger.debug("get_min_max, filepath: %s, band: %s" % (filepath, band_idx))
    ds = gdal.Open(filepath)
    band = ds.GetRasterBand(band_idx)
    band.ComputeStatistics(0)
    min_val = band.GetMinimum()
    max_val = band.GetMaximum()
    ds = None
    return min_val, max_val


def gen_rgb_thumb(red_file, green_file, blue_file, outfile, widthPct=10, heightPct=10, scaleParams=[],
                  with_overwrite=False, srcNodata=const.Zero, vrtNodata=const.Zero):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"gen_rgb_thumb, outfile exists: {outfile}, skip.")
        return
    file_util.mkdir_for_file(outfile)
    logger.info(f"r: {red_file}, g: {green_file}, b: {blue_file}, outfile: {outfile}")
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        options = gdal.BuildVRTOptions(srcNodata=srcNodata, VRTNodata=vrtNodata, separate=True)
        gdal.BuildVRT(srcDSOrSrcDSTab=[red_file, green_file, blue_file], destName=tmp_vrt, options=options)

        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
        options = gdal.TranslateOptions(format="JPEG", outputType=gdal.GDT_Byte,
                                        widthPct=widthPct, heightPct=heightPct, bandList=[1, 2, 3],
                                        scaleParams=[scaleParams])
        # empty scale params with use automatically detected min max, 0, 255
        gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
        os.chmod(outfile, 0o644)


def gen_gray_thumb(infile, outfile, with_overwrite=False, srcNodata=const.Zero, vrtNodata=const.Zero,
                   widthPct=10, heightPct=10, rescale=True, rescalePctMin=1, rescalePctMax=99):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exists: {outfile}, skip.")
        return
    logger.info(f"gen_gray_thumb, infile: {infile}, outfile: {outfile}")
    file_util.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)

    scaleParams = []
    if rescale:
        info = ImgBasicInfo(infile)
        arr = readFile2Arr1d(infile)
        arr = nb_util.replace_1d(arr, [info.nodata], np.nan)
        srcMin = round(nb_util.nan_percentile_1d(a=arr, q=rescalePctMin))
        srcMax = round(nb_util.nan_percentile_1d(a=arr, q=rescalePctMax))
        scaleParams = [srcMin, srcMax]

    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        options = gdal.BuildVRTOptions(srcNodata=srcNodata, VRTNodata=vrtNodata, separate=True)
        gdal.BuildVRT(srcDSOrSrcDSTab=[infile], destName=tmp_vrt, options=options)

        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
        options = gdal.TranslateOptions(format="JPEG", outputType=gdal.GDT_Byte,
                                        widthPct=widthPct, heightPct=heightPct, bandList=[1],
                                        scaleParams=[scaleParams])  # empty scale params
        gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
        os.chmod(outfile, 0o644)


def layerstack(infiles, outfile, with_overwrite=False, bands_desc_dict=None):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning("the target outfile exists, skip. file: %s" % outfile)
        return
    info = ImgBasicInfo(infiles[0])
    nodata = info.nodata
    file_util.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        options = gdal.BuildVRTOptions(srcNodata=nodata, VRTNodata=nodata, separate=True)
        gdal.BuildVRT(srcDSOrSrcDSTab=infiles, destName=tmp_vrt, options=options)
        co = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        options = gdal.TranslateOptions(format="GTiff", creationOptions=co)
        gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
        os.chmod(outfile, 0o644)

    if bands_desc_dict is not None:
        set_band_desc(outfile, bands_desc_dict)


def core(infiles, outfile, with_overwrite=False, with_txt=True, with_overview=True):
    if not with_overwrite and file_util.exists(outfile):
        logger.warning(f"outfile exists: {outfile}")
        return
    logger.debug(f"files for vrt: {infiles}")

    info = ImgBasicInfo(infiles[0])
    nodata = info.nodata
    file_util.mkdir_for_file(outfile)
    dirname, basename = os.path.split(outfile)
    with tempfile.NamedTemporaryFile(prefix="%s%s." % (const.PREFIX_TMP, basename),
                                     suffix=const.SUFFIX_VRTTMP, dir=const.TMP_DIR) as fp:
        tmp_vrt = fp.name
        options = gdal.BuildVRTOptions(srcNodata=nodata, VRTNodata=nodata, separate=True)
        gdal.BuildVRT(srcDSOrSrcDSTab=infiles, destName=tmp_vrt, options=options)

        co = ["COMPRESS=LZW", "PREDICTOR=2", "TILED=YES"]
        options = gdal.TranslateOptions(format="GTiff", creationOptions=co)
        gdal.Translate(srcDS=tmp_vrt, destName=outfile, options=options)
        os.chmod(outfile, 0o644)

        if with_txt:
            logger.info("write files txt...")
            filelist = f"{os.path.splitext(outfile)[0]}.files.txt"
            with open(filelist, 'w') as the_file:
                for file in infiles:
                    the_file.write(f'{file}\n')
        if with_overview:
            logger.info(f"gen_overview for file: {outfile}")
            gen_overview.do(outfile)
        logger.info(f"done: {outfile}")


def set_band_desc(infile, band_desc_dict):
    """
    filepath: path/virtual path/uri to raster
    bands:    ((band, description), (band, description),...)
    """
    ds = gdal.Open(infile, gdal.GA_Update)
    for band, desc in band_desc_dict:
        rb = ds.GetRasterBand(band)
        rb.SetDescription(desc)
    del ds
