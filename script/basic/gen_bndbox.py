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

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import box
from skimage import measure
from tqdm import tqdm

from awards.common import yml_logging
from awards.util import file_util

yml_logging.setup_logging()
logger = logging.getLogger(__name__)

# Width	172508
# Height 172508

min_area_pixels = 100  # Minimum area (in pixels)
# block_size = 102400  # Size of block to process
block_size = 180000  # Size of block to process


def do(input_raster, output_shapefile, buffer_deg=0, with_overwrite=False):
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

        # Loop over blocks
        for row_off in tqdm(range(0, height, block_size), desc="Processing rows"):
            for col_off in range(0, width, block_size):
                # Define window size (clip at image edges)
                win_width = min(block_size, width - col_off)
                win_height = min(block_size, height - row_off)
                window = Window(col_off, row_off, win_width, win_height)

                # Read window data
                block = src.read(1, window=window)

                if np.sum(block) == 0:
                    continue  # Skip empty blocks

                # Label connected components
                labels = measure.label(block, connectivity=2)

                for region in measure.regionprops(labels):
                    if region.area >= min_area_pixels:
                        minr, minc, maxr, maxc = region.bbox
                        # Convert local block coords to global pixel coords
                        global_minc = col_off + minc
                        global_maxc = col_off + maxc
                        global_minr = row_off + minr
                        global_maxr = row_off + maxr
                        # Convert pixel coords to geocoords
                        xmin, ymin = rasterio.transform.xy(transform, global_maxr, global_minc, offset='ul')
                        xmax, ymax = rasterio.transform.xy(transform, global_minr, global_maxc, offset='ul')

                        # geom = box(xmin, ymin, xmax, ymax) 
                        geom = box(xmin - buffer_deg, ymin - buffer_deg, xmax + buffer_deg, ymax + buffer_deg)
                        bboxes.append(geom)

    # Save all bounding boxes as shapefile
    gdf = gpd.GeoDataFrame(geometry=bboxes, crs=crs)
    gdf.to_file(output_shapefile)

    logger.info(f"Saved {len(bboxes)} bounding boxes to {output_shapefile}")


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
    parser.add_argument("-b",
                        "--buffer_deg",
                        required=False,
                        type=float,
                        default=0,
                        help="buffer in degree")
    parser.add_argument("--with-overwrite",
                        dest="with_overwrite",
                        action='store_true',
                        help="whether to overwrite the previous output files, default is False")

    args = parser.parse_args()
    logger.info("Usage: %s" % (" ".join([x for x in sys.argv])))
    logger.debug("Args: %s" % vars(args))
    infile = args.infile
    outfile = args.outfile
    buffer_deg = args.buffer_deg
    with_overwrite = args.with_overwrite

    do(infile, outfile, buffer_deg, with_overwrite)


if __name__ == '__main__':
    try:
        logger.info("starting...")
        begin_time = datetime.now()
        main()
        logger.info("done. running_time: %s" % (datetime.now() - begin_time))
    except Exception as e:
        logger.exception(e)
        sys.exit(-1)
