from __future__ import annotations

from typing import Sequence

import torch

from awards.common import const
from awards.compute.composite import CompositeResult, medoid_composite
from awards.geo.warp_lut import StaticWarpLUT, apply_warp_lut


def warp_tile_stack(
    tiles: Sequence[torch.Tensor],
    luts: Sequence[StaticWarpLUT | torch.Tensor],
    *,
    nodata: int | float,
) -> torch.Tensor:
    warped = [
        apply_warp_lut(lut, arr, src_nodata=nodata, dst_nodata=nodata)
        for lut, arr in zip(luts, tiles)
    ]
    return torch.stack(warped, dim=0)


def deg_tile_overlap_medoid(
    utm_values: Sequence[torch.Tensor],
    luts: Sequence[StaticWarpLUT | torch.Tensor],
    *,
    utm_doys: Sequence[torch.Tensor] | None = None,
    utm_qas: Sequence[torch.Tensor] | None = None,
    invalid_values: Sequence[int | float] | None = None,
    nodata: int | float = const.HLS_NO_DATA,
) -> CompositeResult:
    """Warp ``M`` overlapping UTM tiles via static LUTs and resolve overlaps via QA medoid."""
    m = len(utm_values)
    if m == 0:
        raise ValueError("utm_values must be non-empty.")
    if len(luts) != m:
        raise ValueError(f"luts length ({len(luts)}) != utm_values length ({m}).")
    if utm_doys is not None and len(utm_doys) != m:
        raise ValueError(f"utm_doys length ({len(utm_doys)}) != utm_values length ({m}).")
    if utm_qas is not None and len(utm_qas) != m:
        raise ValueError(f"utm_qas length ({len(utm_qas)}) != utm_values length ({m}).")

    dev = utm_values[0].device
    dev_luts: list[StaticWarpLUT | torch.Tensor] = [
        lut.to(dev) if isinstance(lut, StaticWarpLUT) else lut.to(dev) for lut in luts
    ]

    val_stack = warp_tile_stack(utm_values, dev_luts, nodata=nodata)
    doy_stack = warp_tile_stack(utm_doys, dev_luts, nodata=const.Int16_NoData) if utm_doys is not None else None
    qa_stack = warp_tile_stack(utm_qas, dev_luts, nodata=const.UInt8_NoData) if utm_qas is not None else None

    return medoid_composite(
        val_stack,
        qa=qa_stack,
        doys=doy_stack,
        invalid_values=(nodata,) if invalid_values is None else invalid_values,
        nodata=nodata,
    )


def deg_tile_overlap_obs(
    utm_obs: Sequence[torch.Tensor],
    luts: Sequence[StaticWarpLUT | torch.Tensor],
    *,
    nodata: int = const.UInt8_NoData,
) -> torch.Tensor:
    """Warp ``M`` overlapping UTM observation-count rasters and mosaic via masked max."""
    if not utm_obs:
        raise ValueError("utm_obs must be non-empty.")
    if len(luts) != len(utm_obs):
        raise ValueError(f"luts length ({len(luts)}) != utm_obs length ({len(utm_obs)}).")

    stack = warp_tile_stack(utm_obs, luts, nodata=nodata)
    orig_dtype = stack.dtype
    is_u16 = orig_dtype == torch.uint16
    work = stack.to(torch.int32) if is_u16 else stack
    valid = work != nodata
    any_valid = valid.any(dim=0)
    if work.is_floating_point():
        neg_inf = torch.tensor(float("-inf"), dtype=work.dtype, device=work.device)
        max_val = torch.where(valid, work, neg_inf).amax(dim=0)
    else:
        acc_dtype = torch.int64 if work.dtype in (torch.int32, torch.int64) else torch.int32
        min_sent = torch.tensor(torch.iinfo(acc_dtype).min, dtype=acc_dtype, device=work.device)
        max_val = torch.where(valid, work.to(acc_dtype), min_sent).amax(dim=0).to(work.dtype)
    nd_t = torch.tensor(nodata, dtype=work.dtype, device=work.device)
    out = torch.where(any_valid, max_val, nd_t)
    return out.to(orig_dtype) if is_u16 else out
