#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/03/08 10:01
#
#

# Helper functions
import logging

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm

logger = logging.getLogger(__name__)

def stretch(arr, pmin=2, pmax=98):
    arr = arr.astype(np.float32)

    # Mask invalid values
    mask = (arr == 0) | (arr == -32768)
    arr[mask] = np.nan

    # Compute percentiles ignoring NaNs
    vmin, vmax = np.nanpercentile(arr, (pmin, pmax))

    if vmax == vmin:
        return np.zeros_like(arr, dtype=np.float32)

    out = (arr - vmin) / (vmax - vmin)

    # Optional: keep masked values as 0 (or np.nan if you prefer)
    out[mask] = 0  

    return np.clip(out, 0, 1)


def plot_false_color(r_path, g_path, b_path, title=""):
    logger.info(f"r_path: {r_path}")
    logger.info(f"g_path: {g_path}")
    logger.info(f"b_path: {b_path}")

    with rasterio.open(r_path) as src:
        r = src.read(1)

    with rasterio.open(g_path) as src:
        g = src.read(1)

    with rasterio.open(b_path) as src:
        b = src.read(1)
        
    # True color (R, G, B)
    rgb = np.dstack([
        stretch(r),
        stretch(g),
        stretch(b)
    ])

    # Plot
    ncols = 1
    fig, axes = plt.subplots(1, ncols, figsize=(12, 6))

    if ncols == 1:
        axes = [axes]

    axes[0].imshow(rgb)
    axes[0].set_title(title)
    axes[0].axis("off")

    plt.tight_layout()
    plt.show()


def plot_true_false_color(r_path, g_path, b_path, nir_path=None, title=""):
    logger.info(f"r_path: {r_path}")
    logger.info(f"g_path: {g_path}")
    logger.info(f"b_path: {b_path}")
    logger.info(f"nir_path: {nir_path}")
    if nir_path is not None:
        with rasterio.open(nir_path) as src:
            nir = src.read(1)

    with rasterio.open(r_path) as src:
        r = src.read(1)

    with rasterio.open(g_path) as src:
        g = src.read(1)

    with rasterio.open(b_path) as src:
        b = src.read(1)
        
    # True color (R, G, B)
    true_rgb = np.dstack([
        stretch(r),
        stretch(g),
        stretch(b)
    ])

    # False color (NIR, R, G)
    if nir is not None:
        false_rgb = np.dstack([
            stretch(nir),  # red
            stretch(r),    # green
            stretch(g)     # blue
        ])
    else:
        false_rgb = None

    # Plot
    ncols = 2 if false_rgb is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(12, 6))

    if ncols == 1:
        axes = [axes]

    axes[0].imshow(true_rgb)
    axes[0].set_title(f"{title} - True Color (RGB)")
    axes[0].axis("off")

    if false_rgb is not None:
        axes[1].imshow(false_rgb)
        axes[1].set_title(f"{title} - False Color (NIR-R-G)")
        axes[1].axis("off")

    plt.tight_layout()
    plt.show()


def plot_obs_cnts(tif_path, title="", label=""):
    with rasterio.open(tif_path) as src:
        count = src.read(1).astype(float)
        nodata = src.nodata

    # Mask nodata
    if nodata is not None:
        count[count == nodata] = np.nan

    # Example: assume count is already loaded
    vmin = int(np.nanmin(count))
    vmax = int(np.nanmax(count))

    # Define bin edges (each integer gets its own bin)
    bounds = np.arange(vmin - 0.5, vmax + 1.5, 1)
    norm = BoundaryNorm(bounds, ncolors=plt.cm.viridis.N)

    plt.figure(figsize=(8, 6))
    img = plt.imshow(count, cmap="viridis", norm=norm)

    # 👉 Ticks at bin centers (integers)
    ticks = np.arange(vmin, vmax + 1)

    cbar = plt.colorbar(img, ticks=ticks)
    cbar.set_label(label)

    plt.title(title)
    plt.axis("off")
    plt.show()
    