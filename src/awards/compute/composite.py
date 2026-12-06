from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from awards.common import const


@dataclass(frozen=True)
class CompositeResult:
    """Typed tensor outputs from a single compositing window."""

    value: torch.Tensor
    meta_idx: torch.Tensor
    meta_doy: torch.Tensor | None
    meta_qa: torch.Tensor | None


def build_valid_mask(
    stack: torch.Tensor,
    invalid_values: Sequence[int | float] | None,
) -> torch.Tensor:
    work = stack.to(torch.int32) if stack.dtype == torch.uint16 else stack
    if torch.is_floating_point(work):
        valid = torch.isfinite(work)
    else:
        valid = torch.ones(work.shape, dtype=torch.bool, device=work.device)
    if invalid_values:
        for nd in invalid_values:
            if nd is not None:
                if not work.is_floating_point() and isinstance(nd, float):
                    if nd != nd or not float(nd).is_integer():
                        continue
                    nd = int(nd)
                elif work.is_floating_point() and isinstance(nd, float) and nd != nd:
                    continue
                valid = valid & (work != nd)
    return valid


def medoid_composite(
    stack: torch.Tensor,
    *,
    qa: torch.Tensor | None = None,
    doys: torch.Tensor | Sequence[int] | None = None,
    invalid_values: Sequence[int | float] | None = None,
    nodata: int | float = const.HLS_NO_DATA,
) -> CompositeResult:
    """Compute QA-aware medoid composite over a chronologically sorted ``(K, H, W)`` stack.

    When ``invalid_values`` is omitted, defaults to ``(nodata,)``. When ``qa`` is
    provided, excludes Cloud (``0``) and NoData (``255``), prefers Clear (``1``)
    whenever any Clear observation exists at a pixel, and falls back to High
    Aerosol (``2``) only when no Clear observation exists.
    """
    if stack.ndim != 3:
        raise ValueError(f"Expected 3D (K, H, W) stack, got shape {tuple(stack.shape)}")
    k, h, w = stack.shape
    dev = stack.device
    if k == 0:
        raise ValueError("stack must have K >= 1 observations.")
    if k > 32767:
        raise ValueError(f"stack length K={k} exceeds int16 meta_idx capacity (32767).")

    orig_dtype = stack.dtype
    is_u16 = orig_dtype == torch.uint16
    work = stack.to(torch.int32) if is_u16 else stack

    nd_vals = (nodata,) if invalid_values is None else tuple(invalid_values)
    valid = build_valid_mask(work, nd_vals)

    qa_t: torch.Tensor | None = None
    if qa is not None:
        qa_t = qa.to(device=dev)
        if qa_t.shape != stack.shape:
            raise ValueError(f"qa shape {tuple(qa_t.shape)} != stack shape {tuple(stack.shape)}")
        qa_cmp = qa_t.to(torch.int32) if qa_t.dtype == torch.uint16 else qa_t
        valid_clear = valid & (qa_cmp == const.QA_CLEAR)
        valid_ha = valid & (qa_cmp == const.QA_HA)
        has_clear = valid_clear.any(dim=0, keepdim=True)
        valid = torch.where(has_clear, valid_clear, valid_ha)

    nd_t = torch.tensor(nodata, dtype=work.dtype, device=dev)
    idx_nd = torch.tensor(const.Int16_NoData, dtype=torch.int16, device=dev)

    if k == 1:
        has_valid = valid[0]
        best_idx = torch.zeros((h, w), dtype=torch.long, device=dev)
        out_val = torch.where(has_valid, work[0], nd_t)
        out_idx = torch.where(has_valid, torch.zeros((h, w), dtype=torch.int16, device=dev), idx_nd)
    else:
        if work.is_floating_point():
            sort_sentinel = torch.tensor(float("inf"), dtype=work.dtype, device=dev)
        else:
            sort_sentinel = torch.tensor(torch.iinfo(work.dtype).max, dtype=work.dtype, device=dev)
        sorted_vals, _ = torch.sort(torch.where(valid, work, sort_sentinel), dim=0)

        n_valid = valid.sum(dim=0)
        has_valid = n_valid > 0
        n_safe = n_valid.clamp(min=1)

        lo_idx = ((n_safe - 1) // 2).unsqueeze(0)
        hi_idx = (n_safe // 2).unsqueeze(0)
        if dev.type == "mps" and sorted_vals.dtype == torch.int64:
            row_ids = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1)
            col_ids = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0)
            med_lo = sorted_vals[lo_idx.squeeze(0), row_ids, col_ids].unsqueeze(0)
            med_hi = sorted_vals[hi_idx.squeeze(0), row_ids, col_ids].unsqueeze(0)
        else:
            med_lo = sorted_vals.gather(0, lo_idx)
            med_hi = sorted_vals.gather(0, hi_idx)

        # In 1D, exact minimizers of |x - median| are precisely valid elements equal to med_lo or med_hi.
        # Assigning strictly unique keys 0..k-1 ensures deterministic earliest-index selection on every backend.
        is_med = valid & ((work == med_lo) | (work == med_hi))
        idx_keys = torch.arange(k, dtype=torch.int32, device=dev).view(k, 1, 1)
        best_idx = torch.where(is_med, idx_keys, k).argmin(dim=0)

        if dev.type == "mps" and work.dtype == torch.int64:
            row_ids = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1)
            col_ids = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0)
            gathered_val = work[best_idx, row_ids, col_ids]
        else:
            gathered_val = work.gather(0, best_idx.unsqueeze(0)).squeeze(0)
        out_val = torch.where(has_valid, gathered_val, nd_t)
        out_idx = torch.where(has_valid, best_idx.to(torch.int16), idx_nd)

    if is_u16:
        out_val = out_val.to(orig_dtype)

    out_doy: torch.Tensor | None = None
    if doys is not None:
        doy_t = (
            doys.to(device=dev, dtype=torch.int16)
            if isinstance(doys, torch.Tensor)
            else torch.as_tensor(doys, dtype=torch.int16, device=dev)
        )
        if doy_t.ndim == 1:
            if doy_t.shape[0] != k:
                raise ValueError(f"1D doys length ({doy_t.shape[0]}) != K ({k})")
            picked_doy = doy_t[best_idx]
        elif doy_t.ndim == 3 and doy_t.shape == stack.shape:
            picked_doy = doy_t.gather(0, best_idx.unsqueeze(0)).squeeze(0)
        else:
            raise ValueError(f"doys must have shape ({k},) or {(k, h, w)}, got {tuple(doy_t.shape)}")
        out_doy = torch.where(has_valid, picked_doy, idx_nd)

    out_qa: torch.Tensor | None = None
    if qa_t is not None:
        picked_qa = qa_t.gather(0, best_idx.unsqueeze(0)).squeeze(0).to(torch.uint8)
        qa_nd = torch.tensor(const.UInt8_NoData, dtype=torch.uint8, device=dev)
        out_qa = torch.where(has_valid, picked_qa, qa_nd)

    return CompositeResult(value=out_val, meta_idx=out_idx, meta_doy=out_doy, meta_qa=out_qa)


def count_observations(
    cld_stack: torch.Tensor,
    *,
    clear_val: int = 0,
    nodata_val: int = const.UInt8_NoData,
    out_dtype: torch.dtype = torch.uint8,
    out_nodata: int = const.UInt8_NoData,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(all_obs, valid_obs)`` from a ``(K, H, W)`` cloud-mask stack.

    Valid counts are clamped below ``out_nodata`` (``254`` for ``uint8``) so high
    observation densities (``K >= 255``) never collide with ``out_nodata`` or wrap.
    """
    if cld_stack.ndim != 3:
        raise ValueError(f"Expected 3D (K, H, W) cld_stack, got shape {tuple(cld_stack.shape)}")
    dev = cld_stack.device
    work = cld_stack.to(torch.int32) if cld_stack.dtype == torch.uint16 else cld_stack
    observed = work != nodata_val
    if work.is_floating_point():
        observed = observed & torch.isfinite(work)
    any_observed = observed.any(dim=0)

    all_cnt = observed.sum(dim=0)
    valid_cnt = (observed & (work == clear_val)).sum(dim=0)

    if not out_dtype.is_floating_point:
        max_valid = torch.iinfo(out_dtype).max
        if out_nodata == max_valid:
            max_valid -= 1
        all_cnt = all_cnt.clamp(max=max_valid)
        valid_cnt = valid_cnt.clamp(max=max_valid)

    nd_t = torch.tensor(out_nodata, dtype=out_dtype, device=dev)
    all_obs = torch.where(any_observed, all_cnt.to(out_dtype), nd_t)
    valid_obs = torch.where(any_observed, valid_cnt.to(out_dtype), nd_t)
    return all_obs, valid_obs
