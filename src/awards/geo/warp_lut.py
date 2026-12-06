from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from osgeo import gdal, ogr

from awards.io.reader import RasterGrid, inspect_raster

logger = logging.getLogger(__name__)

DEG_TILE_RE = re.compile(r"^(?P<lat_h>[NS])(?P<lat>\d{2})(?P<lon_h>[EW])(?P<lon>\d{3})$", re.IGNORECASE)
MAX_INT32_PIXELS = int(np.iinfo(np.int32).max)


@dataclass(frozen=True)
class StaticWarpLUT:
    """Reusable nearest-neighbor pixel-ID lookup table between two spatial grids."""

    lut: Any  # int32 np.ndarray or torch.Tensor, shape (dst_H, dst_W), -1 outside footprint
    src_grid: RasterGrid
    dst_grid: RasterGrid
    key: str

    def to(self, device: str | Any) -> "StaticWarpLUT":
        """Return a copy of this LUT with ``lut`` moved onto ``device`` as a contiguous int32 tensor."""
        import torch

        from awards.compute.device import resolve_device

        dev = resolve_device(device)
        if isinstance(self.lut, torch.Tensor):
            t = self.lut.to(device=dev, dtype=torch.int32)
        else:
            t = torch.from_numpy(np.ascontiguousarray(self.lut, dtype=np.int32)).to(dev)
        return StaticWarpLUT(lut=t, src_grid=self.src_grid, dst_grid=self.dst_grid, key=self.key)


def parse_deg_tile_bounds(deg_tile: str) -> tuple[float, float, float, float]:
    """Parse a 1-degree tile ID (SW-corner convention) into ``(xmin, ymin, xmax, ymax)``."""
    m = DEG_TILE_RE.match(str(deg_tile).strip())
    if not m:
        raise ValueError(f"Invalid 1-degree tile ID {deg_tile!r}; expected e.g. 'N40W100' or 'S24W056'.")
    lat_h = m.group("lat_h").upper()
    lon_h = m.group("lon_h").upper()
    lat = int(m.group("lat"))
    lon = int(m.group("lon"))
    if (lat == 0 and lat_h == "S") or (lon == 0 and lon_h == "W"):
        raise ValueError(
            f"Non-canonical zero hemisphere in degree tile {deg_tile!r}; use 'N00'/'E000' instead of 'S00'/'W000'."
        )
    ymin = float(lat) if lat_h == "N" else float(-lat)
    xmin = float(lon) if lon_h == "E" else float(-lon)
    ymax = ymin + 1.0
    xmax = xmin + 1.0
    if ymin < -90.0 or ymax > 90.0 or xmin < -180.0 or xmax > 180.0:
        raise ValueError(f"Degree tile {deg_tile!r} produces out-of-range bounds {(xmin, ymin, xmax, ymax)}.")
    return (xmin, ymin, xmax, ymax)


def read_vector_extent(vector_path: str | Path) -> tuple[float, float, float, float]:
    """Read bounding box ``(xmin, ymin, xmax, ymax)`` from any OGR vector file read-only."""
    path = Path(vector_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vector file not found: {path}")
    ds = ogr.Open(str(path), 0)
    if ds is None:
        raise RuntimeError(f"Failed to open vector dataset {path}: {gdal.GetLastErrorMsg()}")
    try:
        layer = ds.GetLayer(0)
        if layer is None or layer.GetFeatureCount() == 0:
            raise ValueError(f"Vector dataset {path} contains no features.")
        xmin, xmax, ymin, ymax = layer.GetExtent()
        return (float(xmin), float(ymin), float(xmax), float(ymax))
    finally:
        ds = None


def compute_lut_key(
    src_grid: RasterGrid,
    bounds: tuple[float, float, float, float],
    resolution: tuple[float, float],
    dst_srs: str,
    cutline_sig: str | None,
    target_aligned_pixels: bool,
) -> str:
    payload = {
        "gdal": gdal.__version__,
        "src_h": src_grid.height,
        "src_w": src_grid.width,
        "src_geos": [round(float(v), 12) for v in src_grid.geotransform],
        "src_crs": src_grid.crs_wkt,
        "bounds": [round(float(v), 12) for v in bounds],
        "res": [round(float(v), 12) for v in resolution],
        "dst_srs": dst_srs,
        "cutline": cutline_sig,
        "tap": bool(target_aligned_pixels),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def save_warp_lut(warp_lut: StaticWarpLUT, path: str | Path) -> Path:
    """Atomically save a ``StaticWarpLUT`` to a compressed ``.npz`` cache file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lut_np = (
        warp_lut.lut.detach().cpu().numpy()
        if hasattr(warp_lut.lut, "detach")
        else np.asarray(warp_lut.lut)
    )
    src_nd_raw = warp_lut.src_grid.nodata
    if isinstance(src_nd_raw, (float, np.floating)) and math.isnan(float(src_nd_raw)):
        src_nd_meta: Any = "nan"
    elif isinstance(src_nd_raw, np.generic):
        src_nd_meta = src_nd_raw.item()
    else:
        src_nd_meta = src_nd_raw

    meta = {
        "key": warp_lut.key,
        "src_grid": {
            "height": warp_lut.src_grid.height,
            "width": warp_lut.src_grid.width,
            "geotransform": list(warp_lut.src_grid.geotransform),
            "crs_wkt": warp_lut.src_grid.crs_wkt,
            "epsg": warp_lut.src_grid.epsg,
            "dtype": str(warp_lut.src_grid.dtype),
            "nodata": src_nd_meta,
            "count": int(warp_lut.src_grid.count),
            "band_names": list(warp_lut.src_grid.band_names),
        },
        "dst_grid": {
            "height": warp_lut.dst_grid.height,
            "width": warp_lut.dst_grid.width,
            "geotransform": list(warp_lut.dst_grid.geotransform),
            "crs_wkt": warp_lut.dst_grid.crs_wkt,
            "epsg": warp_lut.dst_grid.epsg,
        },
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.stem}.", suffix=".npz", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            lut=np.ascontiguousarray(lut_np, dtype=np.int32),
            meta_json=np.array(json.dumps(meta)),
        )
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        return out_path
    finally:
        tmp_path.unlink(missing_ok=True)


def load_warp_lut(path: str | Path) -> StaticWarpLUT:
    """Load a cached ``StaticWarpLUT`` from a compressed ``.npz`` file."""
    with np.load(str(path), allow_pickle=False) as npz:
        lut = np.ascontiguousarray(npz["lut"], dtype=np.int32)
        meta = json.loads(str(npz["meta_json"].item()))

    sg = meta["src_grid"]
    dg = meta["dst_grid"]
    sg_nd_raw = sg.get("nodata", -1)
    sg_nd = float("nan") if sg_nd_raw == "nan" else sg_nd_raw
    sg_dtype = np.dtype(sg.get("dtype", "int32"))
    src_grid = RasterGrid.from_gdal(
        sg["height"],
        sg["width"],
        sg["geotransform"],
        sg["crs_wkt"],
        dtype=sg_dtype,
        nodata=sg_nd,
        epsg=sg["epsg"],
        count=int(sg.get("count", 1)),
        band_names=tuple(sg.get("band_names", ())),
    )
    dst_grid = RasterGrid.from_gdal(
        dg["height"], dg["width"], dg["geotransform"], dg["crs_wkt"], dtype=np.int32, nodata=-1, epsg=dg["epsg"]
    )
    return StaticWarpLUT(lut=lut, src_grid=src_grid, dst_grid=dst_grid, key=str(meta["key"]))


def build_warp_lut(
    src: RasterGrid | str | Path,
    *,
    resolution: float | tuple[float, float],
    bounds: Sequence[float] | None = None,
    deg_tile: str | None = None,
    ref_shp: str | Path | None = None,
    dst_srs: str = "+proj=latlong",
    cutline_shp: str | Path | None = None,
    target_aligned_pixels: bool = False,
    cache_dir: str | Path | None = None,
) -> StaticWarpLUT:
    """Build (or load from ``cache_dir``) a nearest-neighbor pixel-ID warp LUT."""
    src_grid = src if isinstance(src, RasterGrid) else inspect_raster(src)
    if src_grid.height <= 0 or src_grid.width <= 0:
        raise ValueError(f"Source raster must have positive dimensions, got {src_grid.shape}.")
    if not src_grid.crs_wkt:
        raise ValueError("Source raster lacks CRS metadata.")

    n_src_pixels = src_grid.height * src_grid.width
    if n_src_pixels > MAX_INT32_PIXELS:
        raise ValueError(
            f"Source raster pixel count ({n_src_pixels}) exceeds int32 capacity ({MAX_INT32_PIXELS})."
        )

    if sum(x is not None for x in (bounds, deg_tile, ref_shp)) != 1:
        raise ValueError("Specify exactly one of 'bounds', 'deg_tile', or 'ref_shp'.")

    if bounds is not None:
        if len(bounds) != 4:
            raise ValueError(f"bounds must have 4 elements (xmin, ymin, xmax, ymax), got {bounds!r}")
        out_bounds = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    elif deg_tile is not None:
        out_bounds = parse_deg_tile_bounds(deg_tile)
    else:
        assert ref_shp is not None
        out_bounds = read_vector_extent(ref_shp)

    if out_bounds[0] >= out_bounds[2] or out_bounds[1] >= out_bounds[3]:
        raise ValueError(f"Invalid target bounds (xmin < xmax, ymin < ymax required): {out_bounds}")

    if isinstance(resolution, (tuple, list)):
        if len(resolution) != 2:
            raise ValueError(f"resolution tuple must have 2 elements (xRes, yRes), got {resolution!r}")
        x_res, y_res = float(resolution[0]), float(resolution[1])
    else:
        x_res = y_res = float(resolution)
    if x_res <= 0 or y_res <= 0:
        raise ValueError(f"resolution must be positive, got ({x_res}, {y_res})")

    cutline_sig: str | None = None
    if cutline_shp is not None:
        cpath = Path(cutline_shp).resolve()
        st = cpath.stat()
        prj_path = cpath.with_suffix(".prj")
        prj_sig = f":{prj_path.stat().st_mtime_ns}" if prj_path.is_file() else ""
        cutline_sig = f"{cpath}:{st.st_size}:{st.st_mtime_ns}{prj_sig}"

    key = compute_lut_key(src_grid, out_bounds, (x_res, y_res), dst_srs, cutline_sig, target_aligned_pixels)

    cache_file: Path | None = None
    if cache_dir is not None:
        cache_file = Path(cache_dir).expanduser() / f"warp_lut_{key}.npz"
        if cache_file.is_file():
            try:
                loaded = load_warp_lut(cache_file)
                if loaded.key == key:
                    return loaded
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                logger.warning("Ignoring corrupt warp LUT cache %s (%s); rebuilding.", cache_file, exc)

    mem_src = None
    dst_ds = None
    try:
        id_arr = np.arange(n_src_pixels, dtype=np.int32).reshape(src_grid.height, src_grid.width)
        mem_src = gdal.GetDriverByName("MEM").Create("", src_grid.width, src_grid.height, 1, gdal.GDT_Int32)
        if mem_src is None:
            raise RuntimeError(f"GDAL MEM Create failed: {gdal.GetLastErrorMsg()}")
        mem_src.SetGeoTransform(src_grid.geotransform)
        mem_src.SetProjection(src_grid.crs_wkt)
        sb = mem_src.GetRasterBand(1)
        sb.WriteArray(id_arr)
        sb.SetNoDataValue(-1)

        warp_kwargs: dict[str, Any] = {
            "format": "MEM",
            "dstSRS": dst_srs,
            "resampleAlg": "near",
            "outputBounds": out_bounds,
            "xRes": x_res,
            "yRes": y_res,
            "srcNodata": -1,
            "dstNodata": -1,
            "targetAlignedPixels": bool(target_aligned_pixels),
        }
        if cutline_shp is not None:
            warp_kwargs["cutlineDSName"] = str(cutline_shp)

        dst_ds = gdal.Warp("", mem_src, options=gdal.WarpOptions(**warp_kwargs))
        if dst_ds is None:
            raise RuntimeError(f"gdal.Warp failed while constructing warp LUT: {gdal.GetLastErrorMsg()}")

        lut_arr = np.ascontiguousarray(dst_ds.GetRasterBand(1).ReadAsArray(), dtype=np.int32)
        dst_grid = RasterGrid.from_gdal(
            height=dst_ds.RasterYSize,
            width=dst_ds.RasterXSize,
            geotransform=dst_ds.GetGeoTransform(),
            crs_wkt=dst_ds.GetProjection(),
            dtype=np.int32,
            nodata=-1,
        )
    finally:
        dst_ds = None
        mem_src = None

    result = StaticWarpLUT(lut=lut_arr, src_grid=src_grid, dst_grid=dst_grid, key=key)
    if cache_file is not None:
        save_warp_lut(result, cache_file)
    return result


def is_nan_scalar(val: Any) -> bool:
    return isinstance(val, (float, np.floating)) and math.isnan(float(val))


def validate_fill_for_dtype(val: int | float, dtype: Any, *, name: str) -> None:
    if isinstance(dtype, np.dtype):
        is_int = np.issubdtype(dtype, np.integer)
        if is_int:
            if isinstance(val, (float, np.floating)) and (not math.isfinite(float(val)) or not float(val).is_integer()):
                raise ValueError(f"{name}={val} must be an integer value for dtype {dtype}.")
            info = np.iinfo(dtype)
            if not (info.min <= val <= info.max):
                raise ValueError(f"{name}={val} is out of range for dtype {dtype} [{info.min}, {info.max}].")
    else:
        import torch

        if not dtype.is_floating_point and dtype != torch.bool:
            if isinstance(val, (float, np.floating)) and (not math.isfinite(float(val)) or not float(val).is_integer()):
                raise ValueError(f"{name}={val} must be an integer value for dtype {dtype}.")
            info = torch.iinfo(dtype)
            if not (info.min <= val <= info.max):
                raise ValueError(f"{name}={val} is out of range for dtype {dtype} [{info.min}, {info.max}].")


def apply_warp_lut(
    warp_lut: StaticWarpLUT | np.ndarray | Any,
    src_arr: Any,
    *,
    src_nodata: int | float | None = None,
    dst_nodata: int | float | None = None,
) -> Any:
    """Apply a ``StaticWarpLUT`` (or int32 LUT array/tensor) to a 2D or N-D raster stack."""
    is_torch = hasattr(src_arr, "detach") and hasattr(src_arr, "device") and hasattr(src_arr, "shape")
    fill_val = dst_nodata if dst_nodata is not None else (src_nodata if src_nodata is not None else 0)

    if isinstance(warp_lut, StaticWarpLUT):
        expected_src_shape: tuple[int, int] | None = warp_lut.src_grid.shape
        lut_raw: Any = warp_lut.lut
    else:
        expected_src_shape = None
        lut_raw = warp_lut

    if len(src_arr.shape) < 2:
        raise ValueError(f"src_arr must be at least 2D (..., H, W), got shape {tuple(src_arr.shape)}")
    lead_shape = tuple(src_arr.shape[:-2])
    src_h, src_w = int(src_arr.shape[-2]), int(src_arr.shape[-1])
    if expected_src_shape is not None and (src_h, src_w) != expected_src_shape:
        raise ValueError(
            f"src_arr spatial shape {(src_h, src_w)} does not match LUT src_grid shape {expected_src_shape}."
        )

    n_src = src_h * src_w
    src_nd_is_nan = is_nan_scalar(src_nodata)
    remap_nodata = src_nodata is not None and dst_nodata is not None and (src_nd_is_nan or dst_nodata != src_nodata)

    if is_torch:
        import torch

        validate_fill_for_dtype(fill_val, src_arr.dtype, name="dst_nodata")
        if remap_nodata and not src_nd_is_nan:
            validate_fill_for_dtype(src_nodata, src_arr.dtype, name="src_nodata")

        lut_t = (
            lut_raw.to(device=src_arr.device, dtype=torch.int32)
            if isinstance(lut_raw, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(lut_raw, dtype=np.int32)).to(device=src_arr.device)
        )
        dst_h, dst_w = int(lut_t.shape[0]), int(lut_t.shape[1])
        if n_src == 0:
            return torch.full((*lead_shape, dst_h, dst_w), fill_val, dtype=src_arr.dtype, device=src_arr.device)

        if expected_src_shape is None:
            max_idx = int(lut_t.max().item()) if lut_t.numel() > 0 else -1
            if max_idx >= n_src:
                raise ValueError(f"LUT index {max_idx} out of bounds for src_arr shape {(src_h, src_w)}.")

        valid = lut_t >= 0
        safe_idx = lut_t.clamp(min=0).reshape(-1)
        flat_src = src_arr.reshape(*lead_shape, n_src)

        # PyTorch <= 2.6 lacks CPU/MPS kernels for uint16 index_select/where; reinterpret bits via int16.
        is_u16 = flat_src.dtype == torch.uint16
        work_dtype = torch.int16 if is_u16 else flat_src.dtype
        work_src = flat_src.contiguous().view(torch.int16) if is_u16 else flat_src
        gathered = work_src.index_select(-1, safe_idx).reshape(*lead_shape, dst_h, dst_w)

        work_fill = int(np.uint16(int(fill_val)).view(np.int16)) if is_u16 else fill_val
        fill_tensor = torch.tensor(work_fill, dtype=work_dtype, device=src_arr.device)
        out = torch.where(valid, gathered, fill_tensor)
        if remap_nodata:
            if src_nd_is_nan:
                is_src_nd = torch.isnan(out) if out.is_floating_point() else torch.zeros_like(valid)
            else:
                work_src_nd = int(np.uint16(int(src_nodata)).view(np.int16)) if is_u16 else src_nodata
                src_nd_t = torch.tensor(work_src_nd, dtype=work_dtype, device=src_arr.device)
                is_src_nd = out == src_nd_t
            out = torch.where(is_src_nd, fill_tensor, out)
        return out.view(torch.uint16) if is_u16 else out

    arr_np = np.asarray(src_arr)
    validate_fill_for_dtype(fill_val, arr_np.dtype, name="dst_nodata")
    if remap_nodata and not src_nd_is_nan:
        validate_fill_for_dtype(src_nodata, arr_np.dtype, name="src_nodata")

    lut_np = (
        lut_raw.detach().cpu().numpy().astype(np.int32, copy=False)
        if hasattr(lut_raw, "detach")
        else np.asarray(lut_raw, dtype=np.int32)
    )
    dst_h, dst_w = int(lut_np.shape[0]), int(lut_np.shape[1])
    if n_src == 0:
        return np.full((*lead_shape, dst_h, dst_w), fill_val, dtype=arr_np.dtype)

    if expected_src_shape is None and lut_np.size > 0 and int(lut_np.max()) >= n_src:
        raise ValueError(f"LUT index {int(lut_np.max())} out of bounds for src_arr shape {(src_h, src_w)}.")

    valid_np = lut_np >= 0
    safe_idx_np = np.where(valid_np, lut_np, 0)
    flat_np = arr_np.reshape(*lead_shape, n_src)
    gathered_np = flat_np[..., safe_idx_np]
    fill_scalar = arr_np.dtype.type(fill_val)
    out_np = np.where(valid_np, gathered_np, fill_scalar)
    if remap_nodata:
        if src_nd_is_nan:
            is_src_nd_np = np.isnan(out_np) if np.issubdtype(out_np.dtype, np.floating) else False
        else:
            is_src_nd_np = out_np == arr_np.dtype.type(src_nodata)
        out_np = np.where(is_src_nd_np, fill_scalar, out_np)
    return out_np
