from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import CRSError
from rasterio.transform import Affine
from rasterio.windows import Window, WindowError

DEFAULT_GDAL_ENV: dict[str, Any] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": 64 * 1024 * 1024,
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.jp2,.ovr",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_NUM_THREADS": "ALL_CPUS",
}


@dataclass(frozen=True)
class RasterGrid:
    """Immutable spatial grid and dtype metadata for a raster dataset or window."""

    height: int
    width: int
    transform: Affine
    crs_wkt: str
    epsg: int | None
    dtype: np.dtype
    nodata: int | float | None = None
    count: int = 1
    band_names: tuple[str, ...] = ()

    @property
    def geotransform(self) -> tuple[float, float, float, float, float, float]:
        return self.transform.to_gdal()

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        corners = (
            self.transform * (0, 0),
            self.transform * (self.width, 0),
            self.transform * (self.width, self.height),
            self.transform * (0, self.height),
        )
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @classmethod
    def from_gdal(
        cls,
        height: int,
        width: int,
        geotransform: Sequence[float],
        crs_wkt: str,
        dtype: Any,
        nodata: int | float | None = None,
        count: int = 1,
        band_names: Sequence[str] = (),
        epsg: int | None = None,
    ) -> "RasterGrid":
        if epsg is None and crs_wkt:
            try:
                epsg = CRS.from_wkt(crs_wkt).to_epsg()
            except (CRSError, ValueError):
                epsg = None
        return cls(
            height=int(height),
            width=int(width),
            transform=Affine.from_gdal(*geotransform),
            crs_wkt=crs_wkt,
            epsg=epsg,
            dtype=np.dtype(dtype),
            nodata=nodata,
            count=int(count),
            band_names=tuple(band_names),
        )


def clip_window_to_dataset(ds: rasterio.io.DatasetReader, window: Window | None) -> Window | None:
    if window is None:
        return None
    rounded = window.round_offsets().round_lengths()
    full = Window(0, 0, ds.width, ds.height)
    try:
        clipped = rounded.intersection(full)
    except WindowError as exc:
        raise ValueError(f"Window {window} does not intersect raster {ds.name} ({ds.height}x{ds.width}).") from exc
    if clipped.width <= 0 or clipped.height <= 0:
        raise ValueError(f"Window {window} does not intersect raster {ds.name} ({ds.height}x{ds.width}).")
    return clipped


def nodata_values_match(a: int | float | None, b: int | float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
    return a == b


def grid_from_dataset(
    ds: rasterio.io.DatasetReader,
    *,
    window: Window | None = None,
    band_indices: Sequence[int] | None = None,
    dtype_override: np.dtype | None = None,
) -> RasterGrid:
    if window is not None:
        h, w = int(window.height), int(window.width)
        transform = ds.window_transform(window)
    else:
        h, w = int(ds.height), int(ds.width)
        transform = ds.transform

    crs_wkt = ds.crs.to_wkt() if ds.crs is not None else ""
    epsg = ds.crs.to_epsg() if ds.crs is not None else None
    all_descs = ds.descriptions
    if band_indices is None:
        names = tuple(d or f"band_{i}" for i, d in enumerate(all_descs, start=1))
        cnt = int(ds.count)
        first_idx = 0
    else:
        names = tuple((all_descs[i - 1] or f"band_{i}") for i in band_indices)
        cnt = len(band_indices)
        first_idx = int(band_indices[0]) - 1

    dt = np.dtype(dtype_override) if dtype_override is not None else np.dtype(ds.dtypes[first_idx])
    nd = ds.nodatavals[first_idx] if ds.nodatavals else ds.nodata
    return RasterGrid(
        height=h,
        width=w,
        transform=transform,
        crs_wkt=crs_wkt,
        epsg=epsg,
        dtype=dt,
        nodata=nd,
        count=cnt,
        band_names=names,
    )


def grids_spatially_match(a: RasterGrid, b: RasterGrid, *, tol: float = 1e-6) -> bool:
    """Return True if two grids share identical shape, geotransform, and CRS."""
    if a.shape != b.shape:
        return False
    if not a.transform.almost_equals(b.transform, precision=tol):
        return False
    if a.crs_wkt == b.crs_wkt:
        return True
    if a.epsg is not None and b.epsg is not None:
        return a.epsg == b.epsg
    if not a.crs_wkt or not b.crs_wkt:
        return False
    return CRS.from_wkt(a.crs_wkt) == CRS.from_wkt(b.crs_wkt)


def inspect_raster(path: str | Path, *, gdal_env: dict[str, Any] | None = None) -> RasterGrid:
    """Read only raster header metadata without decoding any pixel blocks."""
    with rasterio.Env(**(DEFAULT_GDAL_ENV | (gdal_env or {}))):
        with rasterio.open(str(path)) as ds:
            return grid_from_dataset(ds)


def read_raster_window(
    path: str | Path,
    *,
    bands: int | Sequence[int] | None = None,
    window: Window | None = None,
    gdal_env: dict[str, Any] | None = None,
    out_dtype: Any = None,
) -> tuple[np.ndarray, RasterGrid]:
    """Read a single raster (full extent or clipped window) into a typed NumPy array."""
    with rasterio.Env(**(DEFAULT_GDAL_ENV | (gdal_env or {}))):
        with rasterio.open(str(path)) as ds:
            eff_window = clip_window_to_dataset(ds, window)
            if isinstance(bands, (int, np.integer)):
                b_idx = int(bands)
                arr = ds.read(b_idx, window=eff_window)
                band_indices: Sequence[int] = (b_idx,)
            elif bands is None:
                arr = ds.read(window=eff_window)
                band_indices = tuple(range(1, ds.count + 1))
            else:
                band_indices = [int(b) for b in bands]
                if not band_indices:
                    raise ValueError("bands sequence must be non-empty.")
                arr = ds.read(band_indices, window=eff_window)

            if out_dtype is not None:
                dt = np.dtype(out_dtype)
                if arr.dtype != dt:
                    arr = arr.astype(dt, copy=False)
            else:
                dt = arr.dtype

            grid = grid_from_dataset(ds, window=eff_window, band_indices=band_indices, dtype_override=dt)
            return arr, grid


def read_raster_stack(
    paths: Sequence[str | Path],
    *,
    band: int = 1,
    window: Window | None = None,
    max_workers: int = 8,
    gdal_env: dict[str, Any] | None = None,
    out_dtype: Any = None,
    check_nodata: bool = False,
    as_torch: bool = False,
    device: str | Any | None = None,
) -> tuple[Any, RasterGrid]:
    """Concurrently read ``N`` aligned rasters into a typed ``(N, H, W)`` array or tensor."""
    if not paths:
        raise ValueError("paths must be non-empty.")

    n = len(paths)
    workers = max(1, min(int(max_workers), n))
    env_cfg = DEFAULT_GDAL_ENV | (gdal_env or {})
    if workers > 1 and (gdal_env is None or "GDAL_NUM_THREADS" not in gdal_env):
        per_worker = max(1, min(4, (os.cpu_count() or 4) // workers))
        env_cfg["GDAL_NUM_THREADS"] = str(per_worker)

    def read_one(p: str | Path) -> tuple[np.ndarray, RasterGrid]:
        return read_raster_window(p, bands=band, window=window, gdal_env=env_cfg, out_dtype=out_dtype)

    if workers == 1:
        results = [read_one(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read_one, paths))

    ref_arr, ref_grid = results[0]
    target_dtype = np.dtype(out_dtype) if out_dtype is not None else ref_arr.dtype
    stack = np.empty((n, ref_grid.height, ref_grid.width), dtype=target_dtype)
    stack[0] = ref_arr

    for i in range(1, n):
        arr_i, grid_i = results[i]
        if not grids_spatially_match(grid_i, ref_grid):
            raise ValueError(
                f"Raster grid mismatch at index {i} ({paths[i]}): "
                f"shape={grid_i.shape}, epsg={grid_i.epsg}, transform={grid_i.transform} "
                f"vs reference {paths[0]}: shape={ref_grid.shape}, epsg={ref_grid.epsg}, transform={ref_grid.transform}."
            )
        if out_dtype is None and arr_i.dtype != target_dtype:
            raise ValueError(
                f"Raster dtype mismatch at index {i} ({paths[i]}): got {arr_i.dtype}, "
                f"expected {target_dtype} (pass out_dtype=... to cast explicitly)."
            )
        if check_nodata and not nodata_values_match(grid_i.nodata, ref_grid.nodata):
            raise ValueError(
                f"Raster nodata mismatch at index {i} ({paths[i]}): got {grid_i.nodata!r}, "
                f"expected {ref_grid.nodata!r} from {paths[0]}."
            )
        stack[i] = arr_i

    out_grid = RasterGrid(
        height=ref_grid.height,
        width=ref_grid.width,
        transform=ref_grid.transform,
        crs_wkt=ref_grid.crs_wkt,
        epsg=ref_grid.epsg,
        dtype=target_dtype,
        nodata=ref_grid.nodata,
        count=n,
        band_names=tuple(Path(str(p)).stem for p in paths),
    )

    if as_torch:
        from awards.compute.device import as_device_tensor

        return as_device_tensor(stack, device=device), out_grid

    return stack, out_grid


def read_multiband_cog(
    path: str | Path,
    *,
    band_names: Sequence[str] | None = None,
    window: Window | None = None,
    gdal_env: dict[str, Any] | None = None,
    out_dtype: Any = None,
    as_torch: bool = False,
    device: str | Any | None = None,
) -> tuple[dict[str, Any], RasterGrid]:
    """Read named bands from a multi-band COG in a single GDAL read call."""
    with rasterio.Env(**(DEFAULT_GDAL_ENV | (gdal_env or {}))):
        with rasterio.open(str(path)) as ds:
            eff_window = clip_window_to_dataset(ds, window)
            descs = tuple((d or f"band_{i}") for i, d in enumerate(ds.descriptions, start=1))
            if len(set(descs)) != len(descs):
                raise ValueError(f"Duplicate band descriptions in {path}: {list(descs)}")
            name_to_idx = {name: i for i, name in enumerate(descs, start=1)}

            if band_names is None:
                selected_names = list(descs)
                indices = list(range(1, ds.count + 1))
            else:
                if len(band_names) == 0:
                    raise ValueError("band_names must be non-empty when provided.")
                if len(set(band_names)) != len(band_names):
                    raise ValueError(f"Duplicate requested band_names: {list(band_names)}")
                missing = [b for b in band_names if b not in name_to_idx]
                if missing:
                    raise KeyError(
                        f"Requested band(s) {missing} not found in {path}; available bands: {list(descs)}"
                    )
                selected_names = list(band_names)
                indices = [name_to_idx[b] for b in selected_names]

            arr = ds.read(indices, window=eff_window)
            if out_dtype is not None:
                dt = np.dtype(out_dtype)
                if arr.dtype != dt:
                    arr = arr.astype(dt, copy=False)
            else:
                dt = arr.dtype

            grid = grid_from_dataset(ds, window=eff_window, band_indices=indices, dtype_override=dt)

    if as_torch:
        from awards.compute.device import as_device_tensor

        return {name: as_device_tensor(arr[i], device=device) for i, name in enumerate(selected_names)}, grid

    return {name: arr[i] for i, name in enumerate(selected_names)}, grid
