from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F

from awards.common import const
from awards.compute.device import as_device_tensor, float_dtype_for_device, resolve_device

N0400_DATE = datetime(2022, 1, 25, 0, 0, 0, tzinfo=timezone.utc)
BASELINE_RE = re.compile(r"(?:^|_)N(?P<num>\d{4})(?:[_.]|$)", re.IGNORECASE)

S2_ALL_SR_BANDS: tuple[str, ...] = tuple(const.S2_SR_LIST)
S2_5KM_GRID_SIZE = 23
S2_TILE_SPAN_IN_5KM = 109800.0 / 5000.0  # 21.96 grid cells across 109.8 km tile


@dataclass(frozen=True)
class S2AngleGrids5km:
    """5 km solar and per-band viewing angle grids parsed from ``MTD_TL.xml``."""

    sza: np.ndarray
    saa: np.ndarray
    vza: dict[str, np.ndarray]
    vaa: dict[str, np.ndarray]


def parse_boa_offset_from_xml(xml_path: str | Path) -> bool | None:
    """Return True if ``MTD_MSIL2A.xml`` specifies a negative ``BOA_ADD_OFFSET``, else False/None."""
    path = Path(xml_path)
    if not path.is_file():
        return None
    tree = ET.parse(path)
    offsets: list[float] = []
    for elem in tree.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "BOA_ADD_OFFSET" and elem.text is not None:
            offsets.append(float(elem.text.strip()))
    if not offsets:
        return None
    return any(v < 0.0 for v in offsets)


def needs_n0400_offset(
    scene_id: str | None = None,
    *,
    baseline: str | None = None,
    sensing_time: datetime | None = None,
    xml_path: str | Path | None = None,
) -> bool:
    """Return ``True`` if a Sentinel-2 L2A scene uses ESA Processing Baseline >= N0400."""
    if xml_path is not None:
        from_xml = parse_boa_offset_from_xml(xml_path)
        if from_xml is not None:
            return from_xml

    for text in (baseline, scene_id):
        if not text:
            continue
        s = str(text).strip()
        m = BASELINE_RE.search(s)
        if m:
            return int(m.group("num")) >= 400
        if "." in s:
            try:
                return float(s.lstrip("Nn")) >= 4.0
            except ValueError:
                pass

    if sensing_time is not None:
        dt = sensing_time if sensing_time.tzinfo is not None else sensing_time.replace(tzinfo=timezone.utc)
        return dt >= N0400_DATE
    return False


def harmonize_s2_dn(
    raw: torch.Tensor | np.ndarray,
    *,
    apply_offset: bool = True,
    offset: int = const.BOA_ADD_OFFSET,
    preserve_signed: bool = True,
    raw_nodata: int = 0,
    out_nodata: int = const.Int16_NoData,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Harmonize raw Sentinel-2 L2A DNs into signed ``int16`` without unsigned wraparound."""
    t = as_device_tensor(raw, device=device)
    if t.is_floating_point():
        is_nd = (~torch.isfinite(t)) | (t == float(raw_nodata))
        x = torch.where(is_nd, 0.0, torch.round(t)).to(torch.int32)
    else:
        x = t.to(torch.int32)
        is_nd = x == int(raw_nodata)

    nd_i16 = torch.tensor(out_nodata, dtype=torch.int16, device=x.device)

    if apply_offset:
        off = int(offset)
        adj = (x - off).clamp(min=-32767, max=32767).to(torch.int16)
        if preserve_signed:
            return torch.where(is_nd, nd_i16, adj)
        gt = (~is_nd) & (x > off)
        eq = (~is_nd) & (x == off)
        one = torch.tensor(1, dtype=torch.int16, device=x.device)
        return torch.where(gt, adj, torch.where(eq, one, nd_i16))

    clamped = x.clamp(min=-32767, max=32767).to(torch.int16)
    return torch.where(is_nd, nd_i16, clamped)


def resample_s2_band(
    band: torch.Tensor | np.ndarray,
    target_hw: tuple[int, int],
    *,
    mode: str = "nearest",
    nodata: int | float | None = const.Int16_NoData,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Resample a 2D ``(H, W)`` or 3D ``(B, H, W)`` band to ``target_hw``.

    For ``bilinear`` / ``bicubic``, applies normalized convolution so ``nodata``
    pixels never bleed into valid swath edges or wrap integer dtypes.
    """
    t = as_device_tensor(band, device=device)
    if t.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (H, W) or 3D (B, H, W) band, got shape {tuple(t.shape)}")
    tgt_h, tgt_w = int(target_hw[0]), int(target_hw[1])
    src_h, src_w = int(t.shape[-2]), int(t.shape[-1])
    if src_h == tgt_h and src_w == tgt_w:
        return t

    if mode == "nearest":
        orig_dtype = t.dtype
        is_u16 = orig_dtype == torch.uint16
        work = t.to(torch.int32) if is_u16 else t
        y_idx = ((torch.arange(tgt_h, dtype=torch.float32, device=work.device) + 0.5) * (src_h / float(tgt_h))).floor().clamp(0, src_h - 1).to(torch.long)
        x_idx = ((torch.arange(tgt_w, dtype=torch.float32, device=work.device) + 0.5) * (src_w / float(tgt_w))).floor().clamp(0, src_w - 1).to(torch.long)
        out = work[..., y_idx[:, None], x_idx[None, :]].contiguous()
        return out.to(orig_dtype) if is_u16 else out

    if mode not in ("bilinear", "bicubic"):
        raise ValueError(f"Unsupported resample mode {mode!r}; expected 'nearest', 'bilinear', or 'bicubic'.")

    orig_dtype = t.dtype
    is_u16 = orig_dtype == torch.uint16
    work = t.to(torch.int32) if is_u16 else t
    squeezed = work.ndim == 2
    x4 = work.unsqueeze(0).unsqueeze(0) if squeezed else work.unsqueeze(0)

    valid = torch.isfinite(x4) if orig_dtype.is_floating_point else torch.ones_like(x4, dtype=torch.bool)
    nodata_is_nan = isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata))
    if nodata is not None and not nodata_is_nan:
        if not orig_dtype.is_floating_point and isinstance(nodata, (float, np.floating)):
            nd_f = float(nodata)
            if math.isfinite(nd_f) and nd_f.is_integer():
                valid = valid & (x4 != int(nd_f))
        else:
            valid = valid & (x4 != nodata)

    xf = torch.where(valid, x4.to(torch.float32), 0.0)
    wf = valid.to(torch.float32)

    den_bil = F.interpolate(wf, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
    has_support = den_bil >= 0.5
    if mode == "bilinear":
        num = F.interpolate(xf, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
        y = num / torch.where(has_support, den_bil, 1.0)
    else:
        num = F.interpolate(xf, size=(tgt_h, tgt_w), mode="bicubic", align_corners=False)
        den_cub = F.interpolate(wf, size=(tgt_h, tgt_w), mode="bicubic", align_corners=False)
        use_cub = has_support & (den_cub > 0.25)
        y_cub = num / torch.where(use_cub, den_cub, 1.0)
        if torch.all(use_cub | ~has_support):
            y = y_cub
        else:
            num_bil = F.interpolate(xf, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
            y_bil = num_bil / torch.where(has_support, den_bil, 1.0)
            y = torch.where(use_cub, y_cub, y_bil)

    work_dtype = work.dtype
    if not orig_dtype.is_floating_point:
        info = torch.iinfo(orig_dtype)
        lo = float(info.min + 1) if nodata == info.min else float(info.min)
        hi = float(info.max - 1) if nodata == info.max else float(info.max)
        y_typed = torch.round(torch.where(has_support, y, 0.0)).clamp(lo, hi).to(work_dtype)
    else:
        y_typed = y.to(work_dtype)

    if nodata is not None:
        nd_t = torch.tensor(nodata, dtype=work_dtype, device=work.device)
        y_typed = torch.where(has_support, y_typed, nd_t)

    out = y_typed.squeeze(0).squeeze(0) if squeezed else y_typed.squeeze(0)
    return out.to(orig_dtype) if is_u16 else out


def parse_values_list_xml(values_list_elem: ET.Element) -> np.ndarray:
    rows = [[float(tok) for tok in row.text.split()] for row in values_list_elem if row.text is not None]
    if not rows:
        raise ValueError("Empty Values_List in MTD_TL.xml")
    return np.asarray(rows, dtype=np.float64)


def parse_s2_angles_xml(xml_path: str | Path) -> S2AngleGrids5km:
    """Parse solar ``(SZA, SAA)`` and detector-merged viewing ``(VZA, VAA)`` 5 km grids from ``MTD_TL.xml``."""
    path = Path(xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"MTD_TL.xml not found: {path}")

    root = ET.parse(path).getroot()
    tile_angles: ET.Element | None = None
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "Tile_Angles":
            tile_angles = elem
            break
    if tile_angles is None:
        raise ValueError(f"No Tile_Angles element found in {path}")

    sza: np.ndarray | None = None
    saa: np.ndarray | None = None
    vza_accum: dict[str, list[np.ndarray]] = {}
    vaa_accum: dict[str, list[np.ndarray]] = {}

    for child in tile_angles:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "Sun_Angles_Grid":
            for sub in child:
                sub_tag = sub.tag.rsplit("}", 1)[-1]
                vlist = next((c for c in sub if c.tag.rsplit("}", 1)[-1] == "Values_List"), None)
                if vlist is None:
                    continue
                if sub_tag == "Zenith":
                    sza = parse_values_list_xml(vlist)
                elif sub_tag == "Azimuth":
                    saa = parse_values_list_xml(vlist)
        elif tag == "Viewing_Incidence_Angles_Grids":
            band_id = int(child.attrib["bandId"])
            band_name = const.S2_BANDS_ORDER.get(band_id)
            if band_name is None:
                continue
            for sub in child:
                sub_tag = sub.tag.rsplit("}", 1)[-1]
                vlist = next((c for c in sub if c.tag.rsplit("}", 1)[-1] == "Values_List"), None)
                if vlist is None:
                    continue
                if sub_tag == "Zenith":
                    vza_accum.setdefault(band_name, []).append(parse_values_list_xml(vlist))
                elif sub_tag == "Azimuth":
                    vaa_accum.setdefault(band_name, []).append(parse_values_list_xml(vlist))

    if sza is None or saa is None:
        raise ValueError(f"Missing Sun_Angles_Grid Zenith/Azimuth in {path}")

    vza_out: dict[str, np.ndarray] = {}
    vaa_out: dict[str, np.ndarray] = {}
    for band_name, arrs in vza_accum.items():
        stack = np.stack(arrs, axis=0)
        valid_cnt = np.isfinite(stack).sum(axis=0)
        if np.any(valid_cnt > 0):
            total = np.where(np.isfinite(stack), stack, 0.0).sum(axis=0)
            vza_out[band_name] = np.where(valid_cnt > 0, total / np.maximum(valid_cnt, 1), np.nan)

    for band_name, arrs in vaa_accum.items():
        stack = np.stack(arrs, axis=0)
        finite = np.isfinite(stack)
        valid_cnt = finite.sum(axis=0)
        if np.any(valid_cnt > 0):
            rad = np.deg2rad(np.where(finite, stack, 0.0))
            s_mean = np.where(finite, np.sin(rad), 0.0).sum(axis=0) / np.maximum(valid_cnt, 1)
            c_mean = np.where(finite, np.cos(rad), 0.0).sum(axis=0) / np.maximum(valid_cnt, 1)
            deg = np.rad2deg(np.arctan2(s_mean, c_mean)) % 360.0
            deg = np.where(deg >= 360.0, 0.0, deg)
            vaa_out[band_name] = np.where(valid_cnt > 0, deg, np.nan)

    return S2AngleGrids5km(sza=sza, saa=saa, vza=vza_out, vaa=vaa_out)


def fill_angle_grid_5km(arr_2d: np.ndarray) -> np.ndarray:
    """Fill NaNs on a 5 km angle grid using bounded interior interpolation + nearest-edge fill."""
    arr = np.asarray(arr_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D angle grid with shape >= (2, 2), got {arr.shape}.")
    finite = np.isfinite(arr)
    if np.all(finite):
        return arr.copy()
    if not np.any(finite):
        raise ValueError("5 km angle grid contains no finite values.")

    n_rows, n_cols = arr.shape
    col_idx = np.arange(n_cols, dtype=np.float64)
    row_filled = arr.copy()
    for r in range(n_rows):
        m = np.isfinite(arr[r])
        if int(m.sum()) >= 2:
            # Bounded linear interpolation inside valid span + constant edge extension (never diverges!).
            row_filled[r] = np.interp(col_idx, col_idx[m], arr[r, m])

    row_idx = np.arange(n_rows, dtype=np.float64)
    full = row_filled.copy()
    for c in range(n_cols):
        col_v = row_filled[:, c]
        m = np.isfinite(col_v)
        cnt = int(m.sum())
        if cnt == 1:
            full[:, c] = col_v[m][0]
        elif cnt >= 2:
            full[:, c] = np.interp(row_idx, row_idx[m], col_v[m])

    still_bad = ~np.isfinite(full)
    if np.any(still_bad):
        _, nearest_idx = scipy.ndimage.distance_transform_edt(~finite, return_indices=True)
        full = np.where(still_bad, arr[nearest_idx[0], nearest_idx[1]], full)
    return full


def cubic_weights_1d(
    coords: torch.Tensor,
    n_nodes: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Catmull-Rom (a=-0.5) 1D bicubic indices and weights with border clamping."""
    base = torch.floor(coords).to(torch.long)
    t = coords - base.to(coords.dtype)
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    idxs = tuple((base + off).clamp(0, n_nodes - 1) for off in (-1, 0, 1, 2))
    return idxs, (w0, w1, w2, w3)


def sample_angle_grid_5km(
    filled_5km: np.ndarray,
    full_height: int,
    full_width: int,
    *,
    y0: int = 0,
    y1: int | None = None,
    device: torch.device,
    dtype: torch.dtype,
    mode: str = "bicubic",
) -> torch.Tensor:
    """Separably evaluate a filled 5 km grid onto pixel centers of ``[y0:y1, 0:full_width]``.

    Runs natively on CPU, CUDA, ROCm, and Apple MPS without ``F.grid_sample`` border/bicubic limitations.
    """
    n_rows, n_cols = filled_5km.shape
    if n_rows < 2 or n_cols < 2:
        raise ValueError(f"Expected 5 km grid shape >= (2, 2), got {(n_rows, n_cols)}")
    end_y = full_height if y1 is None else int(y1)
    start_y = int(y0)

    if n_rows == S2_5KM_GRID_SIZE and n_cols == S2_5KM_GRID_SIZE:
        y_coords = (torch.arange(start_y, end_y, dtype=dtype, device=device) + 0.5) * (
            S2_TILE_SPAN_IN_5KM / float(full_height)
        )
        x_coords = (torch.arange(0, full_width, dtype=dtype, device=device) + 0.5) * (
            S2_TILE_SPAN_IN_5KM / float(full_width)
        )
    else:
        y_coords = (torch.arange(start_y, end_y, dtype=dtype, device=device) + 0.5) * (
            float(n_rows - 1) / float(full_height)
        )
        x_coords = (torch.arange(0, full_width, dtype=dtype, device=device) + 0.5) * (
            float(n_cols - 1) / float(full_width)
        )

    src = as_device_tensor(filled_5km, device=device, dtype=dtype)

    if mode == "bilinear":
        iy0 = torch.floor(y_coords).to(torch.long)
        wy = (y_coords - iy0.to(dtype)).unsqueeze(1)
        row_interp = src[iy0.clamp(0, n_rows - 1)] * (1.0 - wy) + src[(iy0 + 1).clamp(0, n_rows - 1)] * wy

        ix0 = torch.floor(x_coords).to(torch.long)
        wx = (x_coords - ix0.to(dtype)).unsqueeze(0)
        return row_interp[:, ix0.clamp(0, n_cols - 1)] * (1.0 - wx) + row_interp[:, (ix0 + 1).clamp(0, n_cols - 1)] * wx

    if mode == "bicubic":
        iy, wy = cubic_weights_1d(y_coords, n_rows)
        row_interp = (
            src[iy[0]] * wy[0].unsqueeze(1)
            + src[iy[1]] * wy[1].unsqueeze(1)
            + src[iy[2]] * wy[2].unsqueeze(1)
            + src[iy[3]] * wy[3].unsqueeze(1)
        )
        ix, wx = cubic_weights_1d(x_coords, n_cols)
        return (
            row_interp[:, ix[0]] * wx[0].unsqueeze(0)
            + row_interp[:, ix[1]] * wx[1].unsqueeze(0)
            + row_interp[:, ix[2]] * wx[2].unsqueeze(0)
            + row_interp[:, ix[3]] * wx[3].unsqueeze(0)
        )

    raise ValueError(f"Unsupported angle interpolation mode {mode!r}; expected 'bicubic' or 'bilinear'.")


def interpolate_s2_angle_grid(
    arr_5km: np.ndarray,
    height: int,
    width: int,
    *,
    is_azimuth: bool = False,
    y0: int = 0,
    y1: int | None = None,
    device: str | torch.device = "cpu",
    mode: str = "bicubic",
    prefilled: bool = False,
) -> torch.Tensor:
    """Upsample a 5 km Sentinel-2 angle grid to ``(y1 - y0, width)`` degrees on ``device``."""
    dev = resolve_device(device)
    dtype = float_dtype_for_device(dev)
    arr = np.asarray(arr_5km, dtype=np.float64)

    if is_azimuth:
        rad = np.deg2rad(arr)
        sin_f = np.sin(rad) if prefilled else fill_angle_grid_5km(np.sin(rad))
        cos_f = np.cos(rad) if prefilled else fill_angle_grid_5km(np.cos(rad))
        sin_up = sample_angle_grid_5km(sin_f, height, width, y0=y0, y1=y1, device=dev, dtype=dtype, mode=mode)
        cos_up = sample_angle_grid_5km(cos_f, height, width, y0=y0, y1=y1, device=dev, dtype=dtype, mode=mode)
        deg = torch.remainder(torch.rad2deg(torch.atan2(sin_up, cos_up)), 360.0)
        return torch.where(deg >= 360.0, 0.0, deg)

    filled = arr if prefilled else fill_angle_grid_5km(arr)
    return sample_angle_grid_5km(filled, height, width, y0=y0, y1=y1, device=dev, dtype=dtype, mode=mode)


def build_s2_mean_view_angles_5km(
    grids: S2AngleGrids5km,
    bands: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-node mean ``(VZA_Mean, VAA_Mean)`` 5 km grids, averaging valid nodes before filling."""
    req = tuple(grids.vza.keys()) if bands is None else tuple(bands)
    chosen = [b for b in req if b in grids.vza and b in grids.vaa]
    if not chosen:
        raise ValueError("No matching viewing angle bands available in S2AngleGrids5km.")

    vza_stack = np.stack([np.asarray(grids.vza[b], dtype=np.float64) for b in chosen], axis=0)
    vza_finite = np.isfinite(vza_stack)
    vza_cnt = vza_finite.sum(axis=0)
    vza_raw_mean = np.where(vza_cnt > 0, np.where(vza_finite, vza_stack, 0.0).sum(axis=0) / np.maximum(vza_cnt, 1), np.nan)
    vza_mean = fill_angle_grid_5km(vza_raw_mean)

    vaa_stack = np.stack([np.asarray(grids.vaa[b], dtype=np.float64) for b in chosen], axis=0)
    vaa_finite = np.isfinite(vaa_stack)
    vaa_cnt = vaa_finite.sum(axis=0)
    rad = np.deg2rad(np.where(vaa_finite, vaa_stack, 0.0))
    sin_raw = np.where(vaa_cnt > 0, np.where(vaa_finite, np.sin(rad), 0.0).sum(axis=0) / np.maximum(vaa_cnt, 1), np.nan)
    cos_raw = np.where(vaa_cnt > 0, np.where(vaa_finite, np.cos(rad), 0.0).sum(axis=0) / np.maximum(vaa_cnt, 1), np.nan)
    sin_filled = fill_angle_grid_5km(sin_raw)
    cos_filled = fill_angle_grid_5km(cos_raw)
    vaa_mean = np.rad2deg(np.arctan2(sin_filled, cos_filled)) % 360.0
    vaa_mean = np.where(vaa_mean >= 360.0, 0.0, vaa_mean)
    return vza_mean, vaa_mean
