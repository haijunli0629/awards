from __future__ import annotations

import importlib
from typing import Any

EXPORTS: dict[str, tuple[str, str]] = {
    "CogWriteTask": ("awards.io.cog_writer", "CogWriteTask"),
    "is_discrete_layer": ("awards.io.cog_writer", "is_discrete_layer"),
    "is_metadata_layer": ("awards.io.cog_writer", "is_metadata_layer"),
    "pack_geotiffs_to_multiband_cog": ("awards.io.cog_writer", "pack_geotiffs_to_multiband_cog"),
    "write_cog": ("awards.io.cog_writer", "write_cog"),
    "write_cog_from_grid": ("awards.io.cog_writer", "write_cog_from_grid"),
    "write_cogs_parallel": ("awards.io.cog_writer", "write_cogs_parallel"),
    "DEFAULT_GDAL_ENV": ("awards.io.reader", "DEFAULT_GDAL_ENV"),
    "RasterGrid": ("awards.io.reader", "RasterGrid"),
    "grids_spatially_match": ("awards.io.reader", "grids_spatially_match"),
    "inspect_raster": ("awards.io.reader", "inspect_raster"),
    "read_multiband_cog": ("awards.io.reader", "read_multiband_cog"),
    "read_raster_stack": ("awards.io.reader", "read_raster_stack"),
    "read_raster_window": ("awards.io.reader", "read_raster_window"),
    "SceneRecord": ("awards.io.stac_discovery", "SceneRecord"),
    "discover_local_hls": ("awards.io.stac_discovery", "discover_local_hls"),
    "discover_local_s2": ("awards.io.stac_discovery", "discover_local_s2"),
    "normalize_mgrs_tile": ("awards.io.stac_discovery", "normalize_mgrs_tile"),
    "EO_BAND_CATALOG": ("awards.io.stac_export", "EO_BAND_CATALOG"),
    "awards_interval": ("awards.io.stac_export", "awards_interval"),
    "awards_range_interval": ("awards.io.stac_export", "awards_range_interval"),
    "build_stac_item": ("awards.io.stac_export", "build_stac_item"),
    "write_stac_catalog": ("awards.io.stac_export", "write_stac_catalog"),
}

__all__ = sorted(EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
