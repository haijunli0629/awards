#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/25, 11:18
#
#

import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import shapely.geometry
from osgeo import gdal, ogr

from awards.common import gdal_func
from awards.util import args_util, file_util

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
    if cols is not None:
        if len(rasters) != len(cols):
            raise ValueError("rasters cnt (%s) not equal to cols cnt (%s)" % (len(rasters), len(cols)))
    shp_ds = ogr.Open(pt_shp)
    shp_lyrs = shp_ds.GetLayer()
    pts = []
    pt_ids = []
    # is_custom_id = id_field != FIELD_FID
    for feat in shp_lyrs:
        # if is_custom_id:
        #     pt_id = feat.GetField(id_field)
        # else:
        #     pt_id = feat.GetFID()

        pt_id = feat.GetField(id_field)
        geom = feat.GetGeometryRef()
        pt_cnt = geom.GetGeometryCount()
        if pt_cnt == 0:
            # Non Multipoint
            mx, my = geom.GetX(), geom.GetY()
            pts.append(Pt(pt_id, mx, my))
            pt_ids.append(pt_id)
        else:
            # https://gis.stackexchange.com/questions/285161/extracting-coordinates-from-multipoint-geometries
            # multipoint = feat.GetGeometryRef()
            # pt_cnt = multipoint.GetGeometryCount()
            for i in range(pt_cnt):
                point = geom.GetGeometryRef(i)  # <--- Get the geom at index i
                mx, my = point.GetX(), point.GetY()
                pts.append(Pt(pt_id, mx, my))
                pt_ids.append(pt_id)

    logger.info("extract %s rasters to %s points with id_field (%s) in shp (%s), same_raster_ext: %s" %
                (len(rasters), len(pts), id_field, pt_shp, same_raster_ext))

    i = 0
    cur = 0
    cnt_raster = len(rasters)

    if same_raster_ext:
        # get raster extent
        raster = rasters[0]
        raster_name = file_util.get_filename_in_path(raster)
        xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates(raster)
        bounding_box = shapely.geometry.box(xmin, ymin, xmax, ymax)

        # determine if pt is within the polygon
        ds = gdal.Open(raster)
        geos = ds.GetGeoTransform()
        in_pts = []
        out_pts = []
        for pt in pts:
            point = shapely.geometry.Point(pt.x, pt.y)  # longitude, latitude
            if not bounding_box.contains(point):
                logger.debug("point (%s) not in raster (%s)" % (pt.id, raster_name))
                out_pts.append(pt)
            else:
                in_pts.append(pt)
        ds = None

        cnt_out_pt = len(out_pts)
        if cnt_out_pt > 0:
            logger.warning("%s points are not in raster (%s)" % (cnt_out_pt, raster_name))

        df_in = pd.DataFrame()
        df_in[id_field] = [pt.id for pt in in_pts]

        df_out = pd.DataFrame()
        df_out[id_field] = [pt.id for pt in out_pts]

        # extract values from rasters
        for raster in rasters:
            cur += 1
            logger.info(f"{cur}/{cnt_raster}: {raster}")
            if not file_util.exists(raster):
                raise ValueError("raster not exist: %s" % raster)
            raster_name = file_util.get_filename_in_path(raster)

            ds = gdal.Open(raster)
            if ds is None:
                logger.error("ds for raster (%s) is None, skip." % raster)
                continue

            band = ds.GetRasterBand(1)
            in_pt_values = []
            for pt in in_pts:
                pixel_x = int((pt.x - geos[0]) / geos[1])
                pixel_y = int((pt.y - geos[3]) / geos[5])
                # intval is a numpy array, length=1 as we only asked for 1 pixel value
                intval = band.ReadAsArray(pixel_x, pixel_y, 1, 1)
                cell_val = intval[0][0]
                in_pt_values.append(cell_val)

            if cols is not None:
                column = cols[i]
                i += 1
            else:
                column = raster_name

            df_in[column] = np.array(in_pt_values)
            df_out[column] = np.nan

        df = pd.concat([df_in, df_out], ignore_index=True)
    else:
        df = pd.DataFrame()
        df[id_field] = pt_ids
        for raster in rasters:
            cur += 1
            logger.info(f"{cur}/{cnt_raster}: {raster}")
            out_pt_ids = []
            if not file_util.exists(raster):
                raise ValueError("raster not exist: %s" % raster)
            raster_name = file_util.get_filename_in_path(raster)

            # get raster extent
            xmin, ymin, xmax, ymax = gdal_func.get_extent_coordinates(raster)
            bounding_box = shapely.geometry.box(xmin, ymin, xmax, ymax)

            ds = gdal.Open(raster)
            if ds is None:
                logger.error("ds for raster (%s) is None, skip." % raster)
                continue
            geos = ds.GetGeoTransform()
            band = ds.GetRasterBand(1)
            pt_values = []
            for pt in pts:
                pixel_x = int((pt.x - geos[0]) / geos[1])
                pixel_y = int((pt.y - geos[3]) / geos[5])
                point = shapely.geometry.Point(pt.x, pt.y)  # longitude, latitude
                if not bounding_box.contains(point):
                    logger.debug("point (%s) not in raster (%s)" % (pt.id, raster_name))
                    out_pt_ids.append(pt.id)
                    cell_val = np.nan
                else:
                    # intval is a numpy array, length=1 as we only asked for 1 pixel value
                    intval = band.ReadAsArray(pixel_x, pixel_y, 1, 1)
                    cell_val = intval[0][0]
                pt_values.append(cell_val)
            if cols is not None:
                column = cols[i]
                i += 1
            else:
                column = raster_name
            df[column] = np.array(pt_values)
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


def main():
    parser = argparse.ArgumentParser(description="extract rasters to points in shapefile")
    parser.add_argument("-i",
                        "--infiles",
                        nargs='+',
                        required=True,
                        help="input raster files")
    parser.add_argument("-s",
                        "--shp",
                        required=True,
                        help="point shapefile")
    parser.add_argument("-id_field",
                        "--id_field",
                        required=False,
                        help="id field in point shapefile, default: FID in the feature")
    parser.add_argument("-out_csv",
                        "--out_csv",
                        required=True,
                        help="output csv file")
    args_util.add_arg_for_overwrite(parser)

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infiles = args.infiles
    shp = args.shp
    id_field = args.id_field
    out_csv = args.out_csv
    with_overwrite = args.with_overwrite

    logger.info("infiles: %s, shp: %s, id_field: %s, out_csv: %s" % (infiles, shp, id_field, out_csv))
    if not with_overwrite and file_util.exists(out_csv):
        logger.warning(f"outfile exists: {out_csv}, skip")
        return

    df = extract_to_pt(infiles, shp, id_field=id_field)
    file_util.mkdir_for_file(out_csv)
    df.to_csv(out_csv, index=False, header=True, sep=',', float_format='%.3f')


if __name__ == '__main__':
    try:
        logger.info("extract_rasters_to_pt_shp starting...")
        begin_time = datetime.now()
        main()

        logger.info("extract_rasters_to_pt_shp all done. running_time: %s" % (datetime.now() - begin_time))
        import sys
    except Exception as e:
        logger.exception(e)
        exit(-1)
