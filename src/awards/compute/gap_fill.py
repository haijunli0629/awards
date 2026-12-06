from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from typing import Sequence

import numpy as np
import torch

from awards.common import const
from awards.common.intervals import CompositeFrequency, CompositeInterval, CompositeRule
from awards.compute.device import as_device_tensor, float_dtype_for_device, resolve_device


@dataclass(frozen=True)
class GapFillResult:
    """Out-of-place gap-filled tensors for the requested target intervals."""

    values: torch.Tensor
    meta_idx: torch.Tensor
    meta_doy: torch.Tensor
    meta_qa: torch.Tensor | None
    intervals: tuple[CompositeInterval, ...]


def year_epoch_days(year_t: torch.Tensor) -> torch.Tensor:
    """Exact proleptic Gregorian day count at Jan 1 of ``year_t`` (int64)."""
    y = year_t - 1
    return (
        365 * y
        + torch.div(y, 4, rounding_mode="floor")
        - torch.div(y, 100, rounding_mode="floor")
        + torch.div(y, 400, rounding_mode="floor")
    )


def shift_interval(intv: CompositeInterval, delta: int) -> CompositeInterval:
    """Shift ``intv`` by ``delta`` intervals, respecting leap years for daily composites."""
    if intv.comp_freq == CompositeFrequency.CF_1_Day:
        dt = datetime(intv.year, 1, 1) + timedelta(days=(intv.nth - 1) + delta)
        return CompositeInterval(dt.year, dt.timetuple().tm_yday, intv.comp_freq)
    rule = CompositeRule.get_rule(intv.comp_freq)
    zero_based = (intv.nth - 1) + delta
    year_shift, new_zero = divmod(zero_based, rule.cnt)
    return CompositeInterval(intv.year + year_shift, new_zero + 1, intv.comp_freq)


def select_nearest_neighbor(
    vals: torch.Tensor,
    doys: torch.Tensor,
    years: torch.Tensor,
    valid: torch.Tensor,
    qas: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Select closest valid neighbor along dim 0 (index 0 = closest interval)."""
    if qas is not None:
        valid_clear = valid & (qas == const.QA_CLEAR)
        has_clear = valid_clear.any(dim=0, keepdim=True)
        eligible = torch.where(has_clear, valid_clear, valid & (qas == const.QA_HA))
    else:
        eligible = valid

    found = eligible.any(dim=0)
    best = eligible.to(torch.int8).argmax(dim=0)
    best_u = best.unsqueeze(0)

    sel_val = vals.gather(0, best_u).squeeze(0)
    sel_doy = doys.gather(0, best_u).squeeze(0)
    sel_year = years[best]
    sel_qa = qas.gather(0, best_u).squeeze(0) if qas is not None else None
    return sel_val, sel_doy, sel_year, sel_qa, found


def exact_int_linear_interp(
    pre_v: torch.Tensor,
    nxt_v: torch.Tensor,
    delt_doy: torch.Tensor,
    safe_range: torch.Tensor,
) -> torch.Tensor:
    """Exact int64 linear interpolation with IEEE half-to-even rounding (identical on CPU/CUDA/MPS)."""
    num = delt_doy * (nxt_v - pre_v)
    q = torch.div(num, safe_range, rounding_mode="floor")
    r = num - q * safe_range
    base = pre_v + q
    two_r = r * 2
    round_up = (two_r > safe_range) | ((two_r == safe_range) & ((base & 1) != 0))
    return base + round_up.to(torch.int64)


def linear_gap_fill_strip(
    values: torch.Tensor,
    doys: torch.Tensor,
    intervals: Sequence[CompositeInterval],
    *,
    meta_idx: torch.Tensor | None,
    qa: torch.Tensor | None,
    target_intervals: tuple[CompositeInterval, ...],
    nodata: int | float,
    invalid_values: tuple[int | float, ...],
    is_thermal: bool,
    min_valid: int | float | None,
    max_valid: int | float | None,
    search_radius: int | None,
) -> GapFillResult:
    t_len, h, w = values.shape
    dev = values.device
    comp_freq = intervals[0].comp_freq
    rule = CompositeRule.get_rule(comp_freq)
    radius = int(rule.gap_fill_interval if search_radius is None else search_radius)

    doys_dev = doys.to(device=dev)
    qa_dev = qa.to(device=dev) if qa is not None else None
    idx_nd_t = torch.tensor(const.Int16_NoData, dtype=torch.int16, device=dev)
    if meta_idx is None:
        idx_src = torch.full((t_len, h, w), const.Int16_NoData, dtype=torch.int16, device=dev)
    else:
        idx_src = meta_idx.to(device=dev)

    intv_to_pos = {intv: i for i, intv in enumerate(intervals)}
    min_intv = min(intervals)
    max_intv = max(intervals)

    orig_dtype = values.dtype
    is_u16 = orig_dtype == torch.uint16
    vals_in = values.to(torch.int32) if is_u16 else values
    is_int = not orig_dtype.is_floating_point
    f_dtype = float_dtype_for_device(dev)

    if is_int:
        vals_work = vals_in.to(torch.int64)
        val_valid = torch.ones(vals_in.shape, dtype=torch.bool, device=dev)
    else:
        vals_work = vals_in.to(f_dtype)
        val_valid = torch.isfinite(vals_work)

    for nd in invalid_values:
        if nd is not None:
            if isinstance(nd, (float, np.floating)):
                nd_f = float(nd)
                if math.isnan(nd_f):
                    continue
                if is_int:
                    if not math.isfinite(nd_f) or not nd_f.is_integer():
                        continue
                    nd = int(nd_f)
            val_valid = val_valid & (vals_in != nd)

    nodata_is_nan = isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata))
    if min_valid is not None:
        lo_bound: int | float | None = min_valid
    elif is_thermal:
        lo_bound = None if nodata_is_nan else (nodata + 1)
    else:
        lo_bound = 0
    hi_bound = max_valid if max_valid is not None else 10000
    if lo_bound is not None:
        val_valid = val_valid & (vals_work >= lo_bound)
    if hi_bound is not None:
        val_valid = val_valid & (vals_work <= hi_bound)

    if qa_dev is not None:
        qa_clear_or_ha = (qa_dev == const.QA_CLEAR) | (qa_dev == const.QA_HA)
        val_valid = val_valid & qa_clear_or_ha

    doy_i64 = doys_dev.to(torch.int64)
    cand_valid = val_valid & (doys_dev > 0)

    out_vals = torch.empty((len(target_intervals), h, w), dtype=vals_in.dtype, device=dev)
    out_idxs = torch.empty((len(target_intervals), h, w), dtype=torch.int16, device=dev)
    out_doys = torch.empty((len(target_intervals), h, w), dtype=torch.int16, device=dev)
    out_qas = torch.empty((len(target_intervals), h, w), dtype=torch.uint8, device=dev) if qa_dev is not None else None

    nd_t = torch.tensor(nodata, dtype=vals_in.dtype, device=dev)
    fill_meta_t = torch.tensor(const.META_FILL_VALUE, dtype=torch.int16, device=dev)
    qa_nd_t = torch.tensor(const.QA_NODATA, dtype=torch.uint8, device=dev)
    qa_clear_t = torch.tensor(const.QA_CLEAR, dtype=torch.uint8, device=dev)
    qa_ha_t = torch.tensor(const.QA_HA, dtype=torch.uint8, device=dev)
    qa_miss_clr_t = torch.tensor(const.QA_INTP_MISS_WITH_CLEAR, dtype=torch.uint8, device=dev)
    qa_miss_ha_t = torch.tensor(const.QA_INTP_MISS_WITH_HA, dtype=torch.uint8, device=dev)
    qa_up_ha_t = torch.tensor(const.QA_INTP_HA_WITH_CLEAR, dtype=torch.uint8, device=dev)

    if is_int:
        dt_info = torch.iinfo(orig_dtype)
        clamp_lo, clamp_hi = int(dt_info.min), int(dt_info.max)
    else:
        clamp_lo = clamp_hi = 0

    for out_i, tgt_intv in enumerate(target_intervals):
        if tgt_intv not in intv_to_pos:
            raise KeyError(f"Target interval {tgt_intv} not found in input intervals.")
        pos = intv_to_pos[tgt_intv]

        cur_val = vals_in[pos]
        cur_idx = idx_src[pos]
        cur_doy_map = doys_dev[pos]
        cur_qa = qa_dev[pos] if qa_dev is not None else None
        cur_is_valid = val_valid[pos]

        pre_positions: list[int] = []
        pre_years_list: list[int] = []
        nxt_positions: list[int] = []
        nxt_years_list: list[int] = []
        if tgt_intv > min_intv and tgt_intv < max_intv and radius > 0:
            for step in range(1, radius + 1):
                pre_cand = shift_interval(tgt_intv, -step)
                if pre_cand in intv_to_pos:
                    pre_positions.append(intv_to_pos[pre_cand])
                    pre_years_list.append(pre_cand.year)
                nxt_cand = shift_interval(tgt_intv, step)
                if nxt_cand in intv_to_pos:
                    nxt_positions.append(intv_to_pos[nxt_cand])
                    nxt_years_list.append(nxt_cand.year)

        if not pre_positions or not nxt_positions:
            out_vals[out_i] = torch.where(cur_is_valid, cur_val, nd_t)
            out_idxs[out_i] = torch.where(cur_is_valid, cur_idx, idx_nd_t)
            out_doys[out_i] = torch.where(cur_is_valid, cur_doy_map, idx_nd_t)
            if out_qas is not None and cur_qa is not None:
                out_qas[out_i] = torch.where(cur_is_valid, cur_qa, qa_nd_t)
            continue

        pre_idx_t = torch.tensor(pre_positions, dtype=torch.long, device=dev)
        nxt_idx_t = torch.tensor(nxt_positions, dtype=torch.long, device=dev)
        pre_yr_t = torch.tensor(pre_years_list, dtype=torch.int64, device=dev)
        nxt_yr_t = torch.tensor(nxt_years_list, dtype=torch.int64, device=dev)

        pre_v, pre_d, pre_y, pre_q, pre_ok = select_nearest_neighbor(
            vals_work[pre_idx_t], doy_i64[pre_idx_t], pre_yr_t, cand_valid[pre_idx_t],
            qa_dev[pre_idx_t] if qa_dev is not None else None,
        )
        nxt_v, nxt_d, nxt_y, nxt_q, nxt_ok = select_nearest_neighbor(
            vals_work[nxt_idx_t], doy_i64[nxt_idx_t], nxt_yr_t, cand_valid[nxt_idx_t],
            qa_dev[nxt_idx_t] if qa_dev is not None else None,
        )

        pre_nxt_ok = pre_ok & nxt_ok
        if qa_dev is not None and cur_qa is not None and pre_q is not None and nxt_q is not None:
            pre_nxt_clear = (pre_q == const.QA_CLEAR) & (nxt_q == const.QA_CLEAR)
            pre_nxt_ha = (pre_q == const.QA_HA) | (nxt_q == const.QA_HA)

            fill_missing = (~cur_is_valid) & pre_nxt_ok
            upgrade_ha = cur_is_valid & (cur_qa == const.QA_HA) & pre_nxt_ok & pre_nxt_clear
            to_fill = fill_missing | upgrade_ha

            new_qa = torch.full((h, w), const.QA_NODATA, dtype=torch.uint8, device=dev)
            new_qa = torch.where(cur_is_valid & (cur_qa == const.QA_CLEAR), qa_clear_t, new_qa)
            new_qa = torch.where(cur_is_valid & (cur_qa == const.QA_HA) & (~upgrade_ha), qa_ha_t, new_qa)
            new_qa = torch.where(fill_missing & pre_nxt_clear, qa_miss_clr_t, new_qa)
            new_qa = torch.where(fill_missing & pre_nxt_ha, qa_miss_ha_t, new_qa)
            new_qa = torch.where(upgrade_ha, qa_up_ha_t, new_qa)
        else:
            to_fill = (~cur_is_valid) & pre_nxt_ok
            new_qa = None

        tgt_year_t = torch.tensor(tgt_intv.year, dtype=torch.int64, device=dev)
        cur_doy_center = (
            tgt_intv.nth
            if comp_freq == CompositeFrequency.CF_1_Day
            else int(round(rule.interval * (tgt_intv.nth - 0.5)))
        )
        pre_abs = year_epoch_days(pre_y) + pre_d
        nxt_abs = year_epoch_days(nxt_y) + nxt_d
        tgt_abs = year_epoch_days(tgt_year_t) + cur_doy_center

        range_doy = nxt_abs - pre_abs
        delt_doy = tgt_abs - pre_abs
        can_interp = to_fill & (range_doy > 0)
        safe_range = range_doy.clamp(min=1)

        if is_int:
            interp_i64 = exact_int_linear_interp(pre_v, nxt_v, delt_doy, safe_range)
            interp_typed = interp_i64.clamp(clamp_lo, clamp_hi).to(vals_in.dtype)
        else:
            interp_f = (delt_doy.to(f_dtype) / safe_range.to(f_dtype)) * (nxt_v - pre_v) + pre_v
            interp_typed = interp_f.to(vals_in.dtype)

        out_vals[out_i] = torch.where(can_interp, interp_typed, torch.where(cur_is_valid, cur_val, nd_t))
        out_idxs[out_i] = torch.where(can_interp, fill_meta_t, torch.where(cur_is_valid, cur_idx, idx_nd_t))
        out_doys[out_i] = torch.where(can_interp, fill_meta_t, torch.where(cur_is_valid, cur_doy_map, idx_nd_t))
        if out_qas is not None and new_qa is not None and cur_qa is not None:
            fallback_qa = torch.where(cur_is_valid, cur_qa, qa_nd_t)
            out_qas[out_i] = torch.where(to_fill & (~can_interp), fallback_qa, new_qa)

    return GapFillResult(
        values=out_vals.to(orig_dtype) if is_u16 else out_vals,
        meta_idx=out_idxs,
        meta_doy=out_doys,
        meta_qa=out_qas,
        intervals=target_intervals,
    )


def linear_gap_fill(
    values: torch.Tensor,
    doys: torch.Tensor,
    intervals: Sequence[CompositeInterval],
    *,
    meta_idx: torch.Tensor | None = None,
    qa: torch.Tensor | None = None,
    target_intervals: Sequence[CompositeInterval] | None = None,
    nodata: int | float = const.HLS_NO_DATA,
    invalid_values: Sequence[int | float] | None = None,
    is_thermal: bool = False,
    min_valid: int | float | None = None,
    max_valid: int | float | None = None,
    search_radius: int | None = None,
    tile_chunk_rows: int | None = None,
    device: str | torch.device | None = None,
    return_cpu: bool = False,
) -> GapFillResult:
    """Out-of-place cross-year exact-DOY linear gap fill over a ``(T, H, W)`` cube."""
    if values.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) values tensor, got shape {tuple(values.shape)}")
    t_len, h, w = values.shape
    if len(intervals) != t_len:
        raise ValueError(f"intervals length ({len(intervals)}) != T ({t_len})")
    if doys.shape != values.shape:
        raise ValueError(f"doys shape {tuple(doys.shape)} != values shape {tuple(values.shape)}")
    if meta_idx is not None and meta_idx.shape != values.shape:
        raise ValueError(f"meta_idx shape {tuple(meta_idx.shape)} != values shape {tuple(values.shape)}")
    if qa is not None and qa.shape != values.shape:
        raise ValueError(f"qa shape {tuple(qa.shape)} != values shape {tuple(values.shape)}")
    if tile_chunk_rows is not None and tile_chunk_rows <= 0:
        raise ValueError(f"tile_chunk_rows must be positive, got {tile_chunk_rows}")

    if t_len == 0:
        if target_intervals:
            raise KeyError("target_intervals cannot be non-empty when input intervals is empty.")
        dev = resolve_device(device) if device is not None else values.device
        out_dev = torch.device("cpu") if return_cpu else dev
        empty_val_dt = torch.float32 if (out_dev.type == "mps" and values.dtype == torch.float64) else values.dtype
        return GapFillResult(
            values=torch.empty((0, h, w), dtype=empty_val_dt, device=out_dev),
            meta_idx=torch.empty((0, h, w), dtype=torch.int16, device=out_dev),
            meta_doy=torch.empty((0, h, w), dtype=torch.int16, device=out_dev),
            meta_qa=torch.empty((0, h, w), dtype=torch.uint8, device=out_dev) if qa is not None else None,
            intervals=(),
        )

    comp_freq = intervals[0].comp_freq
    if any(i.comp_freq != comp_freq for i in intervals):
        raise ValueError("All input intervals must share the same CompositeFrequency.")
    if len(set(intervals)) != len(intervals):
        raise ValueError("Duplicate intervals in input intervals sequence.")

    tgt_list = tuple(target_intervals) if target_intervals is not None else tuple(sorted(intervals))
    nd_vals = tuple(invalid_values) if invalid_values is not None else (nodata,)
    dev = resolve_device(device) if device is not None else values.device
    out_dev = torch.device("cpu") if return_cpu else dev

    if h == 0 or tile_chunk_rows is None or tile_chunk_rows >= h:
        res = linear_gap_fill_strip(
            as_device_tensor(values, device=dev),
            as_device_tensor(doys, device=dev),
            intervals,
            meta_idx=as_device_tensor(meta_idx, device=dev) if meta_idx is not None else None,
            qa=as_device_tensor(qa, device=dev) if qa is not None else None,
            target_intervals=tgt_list,
            nodata=nodata,
            invalid_values=nd_vals,
            is_thermal=is_thermal,
            min_valid=min_valid,
            max_valid=max_valid,
            search_radius=search_radius,
        )
        if return_cpu:
            return GapFillResult(
                values=res.values.to("cpu"),
                meta_idx=res.meta_idx.to("cpu"),
                meta_doy=res.meta_doy.to("cpu"),
                meta_qa=res.meta_qa.to("cpu") if res.meta_qa is not None else None,
                intervals=res.intervals,
            )
        return res

    t_out = len(tgt_list)
    out_val_dtype = torch.float32 if (dev.type == "mps" and values.dtype == torch.float64) else values.dtype
    out_v = torch.empty((t_out, h, w), dtype=out_val_dtype, device=out_dev)
    out_i = torch.empty((t_out, h, w), dtype=torch.int16, device=out_dev)
    out_d = torch.empty((t_out, h, w), dtype=torch.int16, device=out_dev)
    out_q = torch.empty((t_out, h, w), dtype=torch.uint8, device=out_dev) if qa is not None else None

    for y0 in range(0, h, tile_chunk_rows):
        y1 = min(y0 + tile_chunk_rows, h)
        strip = linear_gap_fill_strip(
            as_device_tensor(values[:, y0:y1, :], device=dev),
            as_device_tensor(doys[:, y0:y1, :], device=dev),
            intervals,
            meta_idx=as_device_tensor(meta_idx[:, y0:y1, :], device=dev) if meta_idx is not None else None,
            qa=as_device_tensor(qa[:, y0:y1, :], device=dev) if qa is not None else None,
            target_intervals=tgt_list,
            nodata=nodata,
            invalid_values=nd_vals,
            is_thermal=is_thermal,
            min_valid=min_valid,
            max_valid=max_valid,
            search_radius=search_radius,
        )
        out_v[:, y0:y1, :] = strip.values.to(out_dev)
        out_i[:, y0:y1, :] = strip.meta_idx.to(out_dev)
        out_d[:, y0:y1, :] = strip.meta_doy.to(out_dev)
        if out_q is not None and strip.meta_qa is not None:
            out_q[:, y0:y1, :] = strip.meta_qa.to(out_dev)

    return GapFillResult(values=out_v, meta_idx=out_i, meta_doy=out_d, meta_qa=out_q, intervals=tgt_list)
