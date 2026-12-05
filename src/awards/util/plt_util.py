#!/usr/bin/env python
# coding: utf-8
#
# @author : haijunli@umd.edu
# @created : 2024/03/08 10:01
#
#

# Helper functions
import logging
import math

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)

def stretch(arr, pmin=2, pmax=98):
    arr = arr.astype(np.float32)

    # Mask invalid values
    mask = (arr == 0) | (arr == -32768) | (arr < 0)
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
    nir = None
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


def plt_doy(
    granule,
    bands,
    doy_paths,
    ncols=3,
    cmap_name="viridis",
    nodata_vals=(0, 255, 65535),
    vmin=1,
    vmax=366,
    n_bins=24,
    n_legend_bins=8,
    gap_color="red",
):
    """
    Plot per-pixel DOY rasters using discrete colors and a patch legend.

    Parameters
    ----------
    granule : str
        Granule name for figure title.
    bands : list[str]
        Band names, same length as doy_paths.
    doy_paths : list[str]
        Paths to DOY rasters, same length as bands.
    ncols : int
        Number of subplot columns.
    cmap_name : str
        Base matplotlib colormap name used to sample discrete colors.
    nodata_vals : tuple
        Values to treat as nodata and mask out.
    vmin, vmax : int
        DOY clipping range.
    n_bins : int
        Number of discrete DOY color bins.
    n_legend_bins : int
        Number of DOY bins to show in the legend.
    gap_color : str
        Color for value -1 ("Gap-filled").
    """
    if len(bands) != len(doy_paths):
        raise ValueError("bands and doy_paths must have the same length.")
    if vmin >= vmax:
        raise ValueError("vmin must be smaller than vmax.")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    n = len(bands)
    nrows = math.ceil(n / ncols)

    # Build discrete colors:
    # index 0 = gap-filled
    # indices 1..n_bins = DOY bins
    base_cmap = plt.get_cmap(cmap_name)
    doy_colors = base_cmap(np.linspace(0, 1, n_bins))
    colors = np.vstack([np.array([plt.matplotlib.colors.to_rgba(gap_color)]), doy_colors])

    cmap = ListedColormap(colors)
    cmap.set_bad("white")

    # Norm for remapped indices 0..n_bins
    boundaries = np.arange(-0.5, n_bins + 1.5, 1)
    norm = BoundaryNorm(boundaries, cmap.N)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 4.2 * nrows),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, band, path in zip(axes, bands, doy_paths):
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            src_nodata = src.nodata

        # Mask invalid values, but keep -1 as a valid special class
        mask = np.zeros(arr.shape, dtype=bool)

        if src_nodata is not None:
            mask |= (arr == src_nodata)

        for v in nodata_vals:
            if v != -1:
                mask |= (arr == v)

        # mask anything outside accepted range except -1
        mask |= ((arr < -1) | (arr > 366))

        # Remap:
        # -1 -> 0
        # clipped DOY -> 1..n_bins
        arr_idx = np.zeros(arr.shape, dtype=np.int16)

        gap = (arr == -1)
        arr_idx[gap] = 0

        valid = (~mask) & (~gap)
        if np.any(valid):
            arr_clip = np.clip(arr[valid], vmin, vmax)
            scaled = (arr_clip - vmin) / (vmax - vmin)
            bins = np.floor(scaled * n_bins).astype(int)
            bins = np.clip(bins, 0, n_bins - 1)
            arr_idx[valid] = bins + 1

        arr_plot = np.ma.masked_where(mask, arr_idx)

        ax.imshow(arr_plot, cmap=cmap, norm=norm)
        ax.set_title(f"{band}")
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    # Build discrete legend patches
    legend_elements = [
        Patch(facecolor=colors[0], edgecolor="black", label="Gap-filled")
    ]

    # choose a subset of DOY bins for legend
    legend_bin_ids = np.linspace(1, n_bins, min(n_legend_bins, n_bins), dtype=int)

    bin_edges = np.linspace(vmin, vmax, n_bins + 1)
    for idx in legend_bin_ids:
        start = int(round(bin_edges[idx - 1]))
        end = int(round(bin_edges[idx]))
        # label = f"{start}–{end}"
        label = f"{start}"
        legend_elements.append(
            Patch(facecolor=colors[idx], edgecolor="black", label=label)
        )

    fig.legend(
        handles=legend_elements,
        loc="center right",
        title="Day of Year",
        frameon=True,
    )

    fig.subplots_adjust(right=0.84, top=0.90)
    fig.suptitle(f"{granule} Per-pixel DOY", fontsize=14)
    plt.show()

