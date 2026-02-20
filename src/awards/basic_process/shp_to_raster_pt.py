#!/usr/bin/env python
# coding: utf-8

import argparse
import logging
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine
from rasterio.mask import mask
from shapely.geometry import Point, mapping

logger = logging.getLogger(__name__)


def do(in_shp, out_shp, tif):
    logger.info("in_shp: %s, out_shp: %s, tif: %s" % (in_shp, out_shp, tif))
    ds_shp = gpd.read_file(in_shp)
    logger.debug("shp crs: %s" % ds_shp.crs)
    # extract the geometry in GeoJSON format
    geoms = ds_shp.geometry.values  # list of shapely geometries
    logger.info("geoms cnt: %s" % len(geoms))

    logger.info("open tif and mask...")
    # transform to GeJSON format
    trans_geoms = [mapping(geom) for geom in geoms]
    # extract the raster values values within the polygon
    with rasterio.open(tif) as src:
        logger.debug("tif crs: %s" % src.crs)
        try:
            out_image, out_transform = mask(src, trans_geoms, crop=True)
        except Exception as e:  # work on python 3.x
            if "Input shapes do not overlap raster" in str(e):
                logger.warning("Input shapes (%s) do not overlap raster (%s), skip." % (in_shp, tif))
                return False
            else:
                raise e

    logger.info("extract row and column...")
    # no data values of the original raster
    no_data = src.nodata
    # extract the values of the masked array
    data = out_image[0, :, :]
    # extract the row, columns of the valid values
    row, col = np.where(data != no_data)
    value = np.extract(data != no_data, data)

    if len(row) == 0 or len(col) == 0 or len(value) == 0:
        logger.warning("no valid data in row/col/value, tif: %s, skip." % tif)
        return False

    logger.info("transform...")
    # Python affine transforms to
    # transform between the pixel and projected coordinates with out_transform
    # as the affine transform for the subset data
    T1 = out_transform * Affine.translation(0.5, 0.5)  # reference the pixel centre
    rc2xy = lambda r, c: T1 * (c, r)
    df = pd.DataFrame()
    df['col'] = col
    df['row'] = row
    df['value'] = value
    tmp = df.apply(lambda row: rc2xy(row.row, row.col)[0], axis=1)
    df['x'] = df.apply(lambda row: rc2xy(row.row, row.col)[0], axis=1)
    df['y'] = df.apply(lambda row: rc2xy(row.row, row.col)[1], axis=1)
    df['geometry'] = df.apply(lambda row: Point(row['x'], row['y']), axis=1)
    df = df.drop(['col', 'row'], axis=1)
    gdf = gpd.GeoDataFrame(df, geometry=df.geometry, crs=ds_shp.crs)
    # save to a shapefile
    gdf.to_file(out_shp, driver='ESRI Shapefile')
    logger.info("pt cnt: %s, write: %s" % (len(df), out_shp))
    return True


def main():
    parser = argparse.ArgumentParser(description="polygon/polyline to point with tif reference")
    parser.add_argument("-i",
                        "--in_shp",
                        required=True,
                        help="input shp file")
    parser.add_argument("-o",
                        "--out_shp",
                        required=True,
                        help="output shp file")
    parser.add_argument("-t",
                        "--tif",
                        required=True,
                        help="reference tif file for coordinates generation")
    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    in_shp = args.in_shp
    out_shp = args.out_shp
    tif = args.tif

    do(in_shp, out_shp, tif)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
