from __future__ import annotations

import numpy as np
import torch

from awards.common import const
from awards.compute.device import as_device_tensor

HLS_THERMAL_CANONICAL: frozenset[str] = frozenset({"tir1", "tir2"})
HLS_L30_THERMAL_RAW: frozenset[str] = frozenset({"b10", "b11"})


def decode_hls_fmask(
    fmask: torch.Tensor | np.ndarray,
    *,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode raw HLS ``uint8`` Fmask into ``(cld_mask, qa)``.

    Bit rules:
    - ``fmask == 255`` (or out of ``0..254`` / non-finite) -> ``cld = 255``, ``qa = 255`` (NoData)
    - bits 0..4 (``0x1F``) nonzero -> ``cld = 1``, ``qa = 0`` (cloud/shadow/cirrus/snow)
    - bits 0..4 == 0 and bits 6..7 == ``11`` (``0xC0``) -> ``cld = 0``, ``qa = 2`` (high aerosol)
    - bits 0..4 == 0 otherwise -> ``cld = 0``, ``qa = 1`` (clear)
    """
    t = as_device_tensor(fmask, device=device)
    dev = t.device

    if t.dtype == torch.uint8:
        is_nd = t == const.UInt8_NoData
        u8 = t
    else:
        t_cmp = t.to(torch.int32) if t.dtype == torch.uint16 else t
        valid_u8 = (t_cmp >= 0) & (t_cmp < const.UInt8_NoData)
        if t_cmp.is_floating_point():
            valid_u8 = valid_u8 & torch.isfinite(t_cmp)
        is_nd = ~valid_u8
        u8 = torch.where(valid_u8, t_cmp, 0).to(torch.uint8)

    is_cld = (~is_nd) & ((u8 & 0x1F) != 0)
    is_ha = (~is_nd) & (~is_cld) & ((u8 & 0xC0) == 0xC0)

    nd_u8 = torch.tensor(const.UInt8_NoData, dtype=torch.uint8, device=dev)
    cld_mask = torch.where(is_nd, nd_u8, is_cld.to(torch.uint8))

    qa = torch.full(u8.shape, const.QA_CLEAR, dtype=torch.uint8, device=dev)
    qa = torch.where(is_ha, torch.tensor(const.QA_HA, dtype=torch.uint8, device=dev), qa)
    qa = torch.where(is_cld, torch.tensor(const.QA_CLOUD, dtype=torch.uint8, device=dev), qa)
    qa = torch.where(is_nd, nd_u8, qa)
    return cld_mask, qa


def is_hls_thermal_band(band_name: str, *, sensor: Any | None = None) -> bool:
    """Return True for HLS thermal bands (``Tir1``/``Tir2``, or ``B10``/``B11`` on L30 only)."""
    low = str(band_name).strip().lower()
    if low in HLS_THERMAL_CANONICAL:
        return True
    if sensor is not None:
        sensor_str = sensor.name if hasattr(sensor, "name") else str(sensor)
        if sensor_str.strip().upper() == "L30" and low in HLS_L30_THERMAL_RAW:
            return True
    return False


def mask_hls_band(
    band: torch.Tensor | np.ndarray,
    cld_mask: torch.Tensor | np.ndarray,
    *,
    band_name: str = "",
    sensor: Any | None = None,
    is_thermal: bool | None = None,
    with_range_limit: bool = True,
    nodata: int = const.HLS_NO_DATA,
    thermal_min_valid: int = -9998,
) -> torch.Tensor:
    """Apply band-aware valid-range bounds and cloud/NoData masking to an HLS band.

    Optical bands enforce ``[0, 10000]``; thermal bands enforce ``[thermal_min_valid, 10000]``
    so sub-freezing brightness temperatures (``< 0 C``) are preserved.
    """
    if isinstance(band, torch.Tensor):
        t = band
        cld_t = as_device_tensor(cld_mask, device=t.device)
    else:
        cld_t = as_device_tensor(cld_mask)
        t = as_device_tensor(band, device=cld_t.device)
    if t.shape != cld_t.shape:
        raise ValueError(f"band shape {tuple(t.shape)} != cld_mask shape {tuple(cld_t.shape)}")
    orig_dtype = t.dtype
    if not orig_dtype.is_floating_point:
        info = torch.iinfo(orig_dtype)
        if not (info.min <= nodata <= info.max):
            raise ValueError(f"nodata={nodata} out of range for band dtype {orig_dtype} [{info.min}, {info.max}].")

    thermal = is_hls_thermal_band(band_name, sensor=sensor) if is_thermal is None else bool(is_thermal)
    is_u16 = orig_dtype == torch.uint16
    work = t.to(torch.int32) if is_u16 else t
    cld_cmp = cld_t.to(torch.int32) if cld_t.dtype == torch.uint16 else cld_t

    invalid = (cld_cmp != 0) | (work == nodata)
    if work.is_floating_point():
        invalid = invalid | (~torch.isfinite(work))
    if with_range_limit:
        min_val = thermal_min_valid if thermal else 0
        invalid = invalid | (work < min_val) | (work > 10000)

    nd_t = torch.tensor(nodata, dtype=work.dtype, device=work.device)
    out = torch.where(invalid, nd_t, work)
    return out.to(orig_dtype) if is_u16 else out
