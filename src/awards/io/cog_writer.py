from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Sequence as AbcSequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from osgeo import gdal, gdal_array, osr
from rasterio.transform import Affine

from awards.io.reader import RasterGrid

logger = logging.getLogger(__name__)

VALID_OVERVIEW_RESAMPLINGS = ("AUTO", "NEAREST", "AVERAGE", "BILINEAR", "CUBIC", "MODE")

METADATA_PREFIXES = ("metaidx", "metadoy", "metaqa", "meta_", "cld", "allobs", "validobs", "qa", "fmask", "scl")
METADATA_SUFFIXES = ("_cld", "_scl", "_qa")
METADATA_EXACT = frozenset({"qa", "cld", "scl", "fmask", "allobs", "validobs"})

CLASS_PREFIXES = ("agg_mask", "class_id", "class_mask")
CLASS_SUFFIXES = (".mask", ".pred", "_mask", "_pred")
CLASS_EXACT = frozenset({"mask", "pred", "class", "classes"})


def is_metadata_layer(name: str) -> bool:
    """Return True if a band represents provenance/QA/cloud metadata rather than science data."""
    low = str(name).strip().lower()
    if not low:
        return False
    return low in METADATA_EXACT or low.startswith(METADATA_PREFIXES) or low.endswith(METADATA_SUFFIXES)


def is_discrete_layer(name: str) -> bool:
    """Return True if a band represents categorical/discrete values requiring NEAREST overviews."""
    low = str(name).strip().lower()
    if not low:
        return False
    if is_metadata_layer(low):
        return True
    return low in CLASS_EXACT or low.startswith(CLASS_PREFIXES) or low.endswith(CLASS_SUFFIXES)


def crs_to_wkt(crs: Any) -> str:
    if crs is None:
        return ""
    if isinstance(crs, bool):
        raise ValueError(f"Invalid CRS value: {crs!r}")
    if isinstance(crs, (int, np.integer)):
        srs = osr.SpatialReference()
        if srs.ImportFromEPSG(int(crs)) != 0:
            raise ValueError(f"Unsupported EPSG code: {crs}")
        return srs.ExportToWkt()
    if hasattr(crs, "to_wkt"):
        return str(crs.to_wkt())
    s = str(crs).strip()
    if not s:
        return ""
    srs = osr.SpatialReference()
    if srs.SetFromUserInput(s) != 0:
        raise ValueError(f"Unrecognized CRS specification: {crs!r}")
    return srs.ExportToWkt()


def write_cog(
    path: str | Path,
    data: Any,
    *,
    transform: Affine | Sequence[float],
    crs: Any,
    nodata: int | float | Sequence[int | float | None] | None = None,
    band_names: Sequence[str] | None = None,
    compress: str = "ZSTD",
    zstd_level: int = 3,
    blocksize: int = 512,
    predictor: int | str = "AUTO",
    bigtiff: str = "IF_SAFER",
    num_threads: str = "ALL_CPUS",
    overview_resampling: str = "AUTO",
    validate_cog: bool = False,
    discrete: bool | None = None,
    tags: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> Path:
    """Write a 2D ``(H, W)`` or 3D ``(B, H, W)`` array/tensor to a multi-band COG.

    ``transform`` may be a rasterio ``Affine`` or a GDAL 6-tuple
    ``(ulx, xres, xrot, uly, yrot, yres)``.
    """
    out_path = Path(path)
    if not overwrite and out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    if blocksize < 64 or (blocksize & (blocksize - 1)) != 0:
        raise ValueError(f"blocksize must be a power of two >= 64, got {blocksize}")

    comp_upper = compress.upper()
    if comp_upper == "ZSTD" and not (1 <= zstd_level <= 22):
        raise ValueError(f"zstd_level for ZSTD must be in [1, 22], got {zstd_level}")
    if comp_upper == "DEFLATE" and not (1 <= zstd_level <= 12):
        raise ValueError(f"zstd_level for DEFLATE must be in [1, 12], got {zstd_level}")

    if hasattr(data, "detach") and hasattr(data, "cpu") and hasattr(data, "numpy"):
        arr = np.ascontiguousarray(data.detach().cpu().numpy())
    else:
        arr = np.ascontiguousarray(np.asarray(data))

    if arr.ndim == 2:
        arr3d = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        arr3d = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (B, H, W) array, got shape {arr.shape}")

    n_bands, height, width = arr3d.shape
    if band_names is not None:
        if len(band_names) != n_bands:
            raise ValueError(f"band_names length ({len(band_names)}) != band count ({n_bands})")
        names_list = [str(b) for b in band_names]
    else:
        names_list = [f"band_{i}" for i in range(1, n_bands + 1)]

    # GeoTIFF/COG supports a single shared GDAL_NODATA tag across all bands.
    if isinstance(nodata, (AbcSequence, np.ndarray)) and not isinstance(nodata, (str, bytes)):
        nd_seq = list(nodata)
        if len(nd_seq) != n_bands:
            raise ValueError(f"nodata sequence length ({len(nd_seq)}) != band count ({n_bands})")
        non_none = [float(v) for v in nd_seq if v is not None]
        if non_none:
            first_nd = non_none[0]
            all_equal = all(
                (math.isnan(v) and math.isnan(first_nd)) or (v == first_nd) for v in non_none
            )
            if not all_equal or len(non_none) != n_bands:
                raise ValueError(
                    "GeoTIFF/COG supports one shared NoData value across bands; "
                    f"got heterogeneous nodata={nd_seq!r}. Split bands into separate COGs."
                )
            shared_nodata: float | None = first_nd
        else:
            shared_nodata = None
    else:
        shared_nodata = float(nodata) if nodata is not None else None

    gdal_dtype = gdal_array.NumericTypeCodeToGDALTypeCode(arr3d.dtype)
    if gdal_dtype is None:
        raise TypeError(f"Unsupported raster dtype for GDAL COG output: {arr3d.dtype}")

    cog_drv = gdal.GetDriverByName("COG")
    if cog_drv is None:
        raise RuntimeError("GDAL COG driver is unavailable; GDAL >= 3.1 with COG support is required.")

    if isinstance(transform, Affine):
        geos = transform.to_gdal()
    else:
        vals = tuple(float(v) for v in transform)
        if len(vals) != 6:
            raise ValueError(f"Expected 6-element GDAL geotransform or Affine, got {transform!r}")
        geos = vals

    crs_wkt = crs_to_wkt(crs)

    resamp_mode = overview_resampling.upper()
    if resamp_mode not in VALID_OVERVIEW_RESAMPLINGS:
        raise ValueError(
            f"overview_resampling must be one of {VALID_OVERVIEW_RESAMPLINGS}, got {overview_resampling!r}"
        )
    if resamp_mode == "AUTO":
        if discrete is not None:
            resampling = "NEAREST" if discrete else "AVERAGE"
        else:
            resampling = "NEAREST" if any(is_discrete_layer(b) for b in names_list) else "AVERAGE"
    else:
        resampling = resamp_mode

    creation_options = [
        f"COMPRESS={comp_upper}",
        f"BLOCKSIZE={blocksize}",
        f"BIGTIFF={bigtiff}",
        f"NUM_THREADS={num_threads}",
        "OVERVIEWS=AUTO",
        f"OVERVIEW_RESAMPLING={resampling}",
    ]
    if comp_upper in ("ZSTD", "DEFLATE", "LZW"):
        pred_s = str(predictor).strip().upper()
        if pred_s == "AUTO":
            resolved_predictor = "FLOATING_POINT" if np.issubdtype(arr3d.dtype, np.floating) else "STANDARD"
        elif pred_s in ("3", "FLOATING_POINT"):
            resolved_predictor = "FLOATING_POINT"
        elif pred_s in ("2", "STANDARD"):
            resolved_predictor = "STANDARD"
        elif pred_s in ("1", "NO"):
            resolved_predictor = "NO"
        elif pred_s == "YES":
            resolved_predictor = "YES"
        else:
            raise ValueError(f"Unsupported predictor {predictor!r}")
        creation_options.append(f"PREDICTOR={resolved_predictor}")
    if comp_upper in ("ZSTD", "DEFLATE"):
        creation_options.append(f"LEVEL={zstd_level}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.stem}.", suffix=".cog.tmp.tif", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    mem_ds = None
    out_ds = None
    try:
        mem_ds = gdal.GetDriverByName("MEM").Create("", width, height, n_bands, gdal_dtype)
        if mem_ds is None:
            raise RuntimeError(f"GDAL MEM Create failed: {gdal.GetLastErrorMsg()}")
        mem_ds.SetGeoTransform(geos)
        if crs_wkt:
            mem_ds.SetProjection(crs_wkt)
        if tags:
            mem_ds.SetMetadata({str(k): str(v) for k, v in tags.items()})

        for idx in range(n_bands):
            rb = mem_ds.GetRasterBand(idx + 1)
            rb.WriteArray(arr3d[idx])
            rb.SetDescription(names_list[idx])
            if shared_nodata is not None:
                rb.SetNoDataValue(shared_nodata)

        out_ds = cog_drv.CreateCopy(str(tmp_path), mem_ds, strict=0, options=creation_options)
        if out_ds is None:
            raise RuntimeError(f"GDAL COG CreateCopy failed for {out_path}: {gdal.GetLastErrorMsg()}")
        out_ds.FlushCache()
        out_ds = None
        mem_ds = None

        if validate_cog:
            from rio_cogeo.cogeo import cog_validate

            is_valid, errors, _warnings = cog_validate(str(tmp_path), strict=False)
            if not is_valid:
                raise RuntimeError(f"Generated COG failed rio-cogeo validation ({out_path}): {errors}")

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        return out_path
    finally:
        out_ds = None
        mem_ds = None
        tmp_path.unlink(missing_ok=True)
        Path(f"{tmp_path}.aux.xml").unlink(missing_ok=True)


def write_cog_from_grid(
    path: str | Path,
    data: Any,
    grid: RasterGrid,
    *,
    nodata: int | float | Sequence[int | float | None] | None = None,
    band_names: Sequence[str] | None = None,
    **kwargs: Any,
) -> Path:
    """Write ``data`` to a multi-band COG using spatial metadata from ``grid``."""
    effective_nd = grid.nodata if nodata is None else nodata
    ndim = int(data.ndim) if hasattr(data, "ndim") else np.asarray(data).ndim
    n_bands = 1 if ndim == 2 else int(data.shape[0])
    if band_names is not None:
        effective_names: Sequence[str] | None = band_names
    elif grid.band_names and len(grid.band_names) == n_bands:
        effective_names = grid.band_names
    else:
        effective_names = None
    return write_cog(
        path,
        data,
        transform=grid.transform,
        crs=grid.crs_wkt,
        nodata=effective_nd,
        band_names=effective_names,
        **kwargs,
    )


def pack_geotiffs_to_multiband_cog(
    band_files: Mapping[str, str | Path],
    out_path: str | Path,
    *,
    max_workers: int = 8,
    overwrite: bool = True,
    **kwargs: Any,
) -> Path:
    """Pack aligned single-band GeoTIFFs with matching NoData into one multi-band COG."""
    from awards.io.reader import read_raster_stack

    if not band_files:
        raise ValueError("band_files must be non-empty.")

    dst = Path(out_path)
    if not overwrite and dst.is_file() and dst.stat().st_size > 0:
        return dst

    names = list(band_files.keys())
    paths = [band_files[k] for k in names]
    stack, grid = read_raster_stack(paths, band=1, max_workers=max_workers, check_nodata=True)
    return write_cog_from_grid(
        dst,
        stack,
        grid,
        band_names=names,
        overwrite=overwrite,
        **kwargs,
    )


@dataclass
class CogWriteTask:
    """Eager or lazily-materialized specification for writing a single COG."""

    path: str | Path
    data: Any = None
    data_fn: Callable[[], Any] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.data is None) == (self.data_fn is None):
            raise ValueError("CogWriteTask requires exactly one of 'data' or 'data_fn'.")


def write_cogs_parallel(
    tasks: Sequence[CogWriteTask],
    *,
    max_workers: int = 8,
    gdal_threads_per_worker: int | None = None,
) -> list[Path]:
    """Write multiple independent COGs concurrently with bounded memory and thread caps."""
    task_list = list(tasks)
    if not task_list:
        return []

    crs_cache: dict[Any, str] = {}
    prepared: list[tuple[Path, Any, Callable[[], Any] | None, dict[str, Any]]] = []
    for t in task_list:
        out_p = Path(t.path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        kw = dict(t.kwargs)
        if "crs" in kw:
            raw_crs = kw["crs"]
            if isinstance(raw_crs, (int, str)) and not isinstance(raw_crs, bool):
                if raw_crs not in crs_cache:
                    crs_cache[raw_crs] = crs_to_wkt(raw_crs)
                kw["crs"] = crs_cache[raw_crs]
            else:
                kw["crs"] = crs_to_wkt(raw_crs)
        prepared.append((out_p, t.data, t.data_fn, kw))

    n_workers = min(max(1, int(max_workers)), len(prepared))
    if n_workers <= 1:
        results: list[Path] = []
        for out_p, data, data_fn, kw in prepared:
            if not kw.get("overwrite", True) and out_p.is_file() and out_p.stat().st_size > 0:
                results.append(out_p)
                continue
            arr = data_fn() if data_fn is not None else data
            results.append(write_cog(out_p, arr, **kw))
        return results

    if gdal_threads_per_worker is not None:
        per_worker = max(1, int(gdal_threads_per_worker))
    else:
        per_worker = max(1, min(4, (os.cpu_count() or 4) // n_workers))

    def write_task(item: tuple[Path, Any, Callable[[], Any] | None, dict[str, Any]]) -> Path:
        out_p, data, data_fn, kw = item
        if not kw.get("overwrite", True) and out_p.is_file() and out_p.stat().st_size > 0:
            return out_p
        kw_eff = dict(kw)
        kw_eff.setdefault("num_threads", str(per_worker))
        arr = data_fn() if data_fn is not None else data
        return write_cog(out_p, arr, **kw_eff)

    results_out: list[Path] = [Path()] * len(prepared)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        pending: dict[Future[Path], int] = {}
        it = enumerate(prepared)
        exhausted = False
        while not exhausted or pending:
            while not exhausted and len(pending) < n_workers:
                try:
                    idx, item = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending[pool.submit(write_task, item)] = idx
            if not pending:
                break
            done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                idx = pending.pop(fut)
                results_out[idx] = fut.result()

    return results_out
