#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2025/07/14 23:43
#
#
import argparse
import logging
import sys
from datetime import datetime

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import Polygon
from tqdm import tqdm

from awards.util import file_util

logger = logging.getLogger(__name__)

# Width	172508
# Height 172508

min_area_pixels = 100  # Minimum area (in pixels)
# block_size = 102400  # Size of block to process
block_size = 180000  # Size of block to process


def do(input_raster, output_shapefile, with_overwrite=False):
    if not with_overwrite and file_util.exists(output_shapefile):
        logger.warning(f"outfile exist: {output_shapefile}")
        return

    file_util.mkdir_for_file(output_shapefile)
    bboxes = []
    with rasterio.open(input_raster) as src:
        transform = src.transform
        crs = src.crs
        width = src.width
        height = src.height

        for row_off in tqdm(range(0, height, block_size), desc="Processing rows"):
            for col_off in range(0, width, block_size):
                win_width = min(block_size, width - col_off)
                win_height = min(block_size, height - row_off)
                window = Window(col_off, row_off, win_width, win_height)

                # Read block
                block = src.read(1, window=window)

                # Skip empty blocks
                if np.sum(block) == 0:
                    continue

                # Prepare for OpenCV (uint8, 0/255)
                block_uint8 = (block > 0).astype(np.uint8) * 255

                # Find contours
                contours, _ = cv2.findContours(block_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    if cv2.contourArea(cnt) < min_area_pixels:
                        continue

                    # Get min area rectangle
                    rect = cv2.minAreaRect(cnt)
                    box_pts = cv2.boxPoints(rect)  # 4 corner points (float32)
                    box_pts = np.int0(box_pts)

                    # Convert local (block) pixel coords to global image coords
                    global_pts = box_pts + np.array([col_off, row_off])

                    # Convert pixel coords to geospatial coords
                    geo_pts = [rasterio.transform.xy(transform, y, x, offset='center') for x, y in global_pts]
                    polygon = Polygon(geo_pts)

                    bboxes.append(polygon)

    # Save all rotated bounding boxes as shapefile
    gdf = gpd.GeoDataFrame(geometry=bboxes, crs=crs)
    gdf.to_file(output_shapefile)

    logger.info(f"Saved {len(bboxes)} rotated bounding boxes to {output_shapefile}")


def main():
    parser = argparse.ArgumentParser(description="generate bounding boxes from bin classification")
    parser.add_argument("-i",
                        "--infile",
                        required=True,
                        help="input file raster")
    parser.add_argument("-o",
                        "--outfile",
                        required=True,
                        help="output shapefile")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    with_overwrite = args.with_overwrite

    do(infile, outfile, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("gen_bndbox_rotate starting...")
        begin_time = datetime.now()
        main()
        logger.info("gen_bndbox_rotate all done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        exit(-1)
