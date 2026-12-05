#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/25, 11:18
#
#

import logging
import math

import numpy as np
import pandas as pd
from osgeo import gdal, ogr

from awards.util import file_util

logger = logging.getLogger(__name__)
gdal.UseExceptions()
FIELD_FID = "FID"


class Pt:
    def __init__(self, pt_id, x, y):
        self.id = pt_id
        self.x = x
        self.y = y

    def __repr__(self):
        return "Pt(id=%s, x=%s, y=%s)" % (self.id, self.x, self.y)

    def __str__(self):
        return "Pt(id=%s, x=%s, y=%s)" % (self.id, self.x, self.y)


def extract_to_pt(rasters, pt_shp, id_field, cols=None, same_raster_ext=False):
    """ extract single band raster cells to points in shapefile, the points must be in the raster extent """
    if id_field is None:
        id_field = FIELD_FID
    if cols is not None:
        if len(rasters) != len(cols):
            raise ValueError("rasters cnt (%s) not equal to cols cnt (%s)" % (len(rasters), len(cols)))
    if len(rasters) == 0:
        logger.warning("no rasters provided to extract_to_pt")
        return pd.DataFrame(columns=[id_field])

    shp_ds = ogr.Open(pt_shp)
    if shp_ds is None:
        raise ValueError(f"failed to open shapefile: {pt_shp}")
    shp_lyrs = shp_ds.GetLayer()
    layer_defn = shp_lyrs.GetLayerDefn()
    field_names = {layer_defn.GetFieldDefn(k).GetName() for k in range(layer_defn.GetFieldCount())}
    use_fid = (id_field == FIELD_FID and FIELD_FID not in field_names)

    pts = []
    pt_ids = []
    for feat in shp_lyrs:
        pt_id = feat.GetFID() if use_fid else feat.GetField(id_field)
        geom = feat.GetGeometryRef()
        if geom is None:
            logger.warning("feature (%s) has null geometry, skip." % pt_id)
            continue
        pt_cnt = geom.GetGeometryCount()
        if pt_cnt == 0:
            # Non Multipoint
            mx, my = geom.GetX(), geom.GetY()
            pts.append(Pt(pt_id, mx, my))
            pt_ids.append(pt_id)
        else:
            for k in range(pt_cnt):
                point = geom.GetGeometryRef(k)
                mx, my = point.GetX(), point.GetY()
                pts.append(Pt(pt_id, mx, my))
                pt_ids.append(pt_id)
    shp_ds = None

    logger.info("extract %s rasters to %s points with id_field (%s) in shp (%s), same_raster_ext: %s" %
                (len(rasters), len(pts), id_field, pt_shp, same_raster_ext))

    cnt_raster = len(rasters)

    if same_raster_ext:
        # get raster extent and pixel bounds from first raster
        raster = rasters[0]
        raster_name = file_util.get_filename_in_path(raster)
        ds = gdal.Open(raster)
        if ds is None:
            raise ValueError(f"failed to open reference raster: {raster}")
        geos = ds.GetGeoTransform()
        xsize_ref = ds.RasterXSize
        ysize_ref = ds.RasterYSize
        ds = None

        in_pts = []
        in_px = []
        out_pts = []
        for pt in pts:
            pixel_x = math.floor((pt.x - geos[0]) / geos[1])
            pixel_y = math.floor((pt.y - geos[3]) / geos[5])
            if 0 <= pixel_x < xsize_ref and 0 <= pixel_y < ysize_ref:
                in_pts.append(pt)
                in_px.append((pixel_x, pixel_y))
            else:
                logger.debug("point (%s) not in raster (%s)" % (pt.id, raster_name))
                out_pts.append(pt)

        cnt_out_pt = len(out_pts)
        if cnt_out_pt > 0:
            logger.warning("%s points are not in raster (%s)" % (cnt_out_pt, raster_name))

        df_in = pd.DataFrame()
        df_in[id_field] = [pt.id for pt in in_pts]

        df_out = pd.DataFrame()
        df_out[id_field] = [pt.id for pt in out_pts]

        # extract values from rasters
        for idx, raster in enumerate(rasters):
            logger.info(f"{idx + 1}/{cnt_raster}: {raster}")
            if not file_util.exists(raster):
                raise ValueError("raster not exist: %s" % raster)
            raster_name = file_util.get_filename_in_path(raster)
            column = cols[idx] if cols is not None else raster_name

            ds = gdal.Open(raster)
            if ds is None:
                logger.error("ds for raster (%s) is None, skip." % raster)
                continue

            band = ds.GetRasterBand(1)
            band_nodata = band.GetNoDataValue()
            in_pt_values = []
            for pixel_x, pixel_y in in_px:
                intval = band.ReadAsArray(pixel_x, pixel_y, 1, 1)
                cell_val = intval[0][0]
                if band_nodata is not None and (
                    (np.isnan(band_nodata) and np.isnan(cell_val)) or cell_val == band_nodata
                ):
                    cell_val = np.nan
                in_pt_values.append(cell_val)
            ds = None

            df_in[column] = np.array(in_pt_values, dtype=np.float64 if any(pd.isna(in_pt_values)) else None)
            df_out[column] = np.nan

        df = pd.concat([df_in, df_out], ignore_index=True)
    else:
        df = pd.DataFrame()
        df[id_field] = pt_ids
        for idx, raster in enumerate(rasters):
            logger.info(f"{idx + 1}/{cnt_raster}: {raster}")
            out_pt_ids = []
            if not file_util.exists(raster):
                raise ValueError("raster not exist: %s" % raster)
            raster_name = file_util.get_filename_in_path(raster)
            column = cols[idx] if cols is not None else raster_name

            ds = gdal.Open(raster)
            if ds is None:
                logger.error("ds for raster (%s) is None, skip." % raster)
                continue
            geos = ds.GetGeoTransform()
            xsize_r = ds.RasterXSize
            ysize_r = ds.RasterYSize
            band = ds.GetRasterBand(1)
            band_nodata = band.GetNoDataValue()
            pt_values = []
            for pt in pts:
                pixel_x = math.floor((pt.x - geos[0]) / geos[1])
                pixel_y = math.floor((pt.y - geos[3]) / geos[5])
                if not (0 <= pixel_x < xsize_r and 0 <= pixel_y < ysize_r):
                    logger.debug("point (%s) not in raster (%s)" % (pt.id, raster_name))
                    out_pt_ids.append(pt.id)
                    cell_val = np.nan
                else:
                    intval = band.ReadAsArray(pixel_x, pixel_y, 1, 1)
                    cell_val = intval[0][0]
                    if band_nodata is not None and (
                        (np.isnan(band_nodata) and np.isnan(cell_val)) or cell_val == band_nodata
                    ):
                        cell_val = np.nan
                pt_values.append(cell_val)
            ds = None
            df[column] = np.array(pt_values, dtype=np.float64 if any(pd.isna(pt_values)) else None)
            cnt_out_pt = len(out_pt_ids)
            if cnt_out_pt > 0:
                logger.warning("%s points are not in raster (%s)" % (cnt_out_pt, raster_name))

    # drop rows containing NaN due to out of bounding box
    df_cp = df.copy()
    df_cp = df_cp.sort_values(id_field)
    df_cp = df_cp.drop([id_field], axis=1)
    df_cp = df_cp.dropna(how='all')
    df = df.iloc[df_cp.index]

    # df = df.sort_values(id_field)
    # df = df.drop([id_field], axis=1)
    # df = df.dropna(how='all')

    return df
