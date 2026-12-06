from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from awards.compute.device import (
    as_device_tensor,
    float_dtype_for_device,
    maybe_compile,
    normalize_invalid_values,
    resolve_device,
)

PERCENTILES: tuple[tuple[str, int], ...] = (
    ("p10", 10),
    ("p25", 25),
    ("p50", 50),
    ("p75", 75),
    ("p90", 90),
)

INTERVAL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("p90", "smax", "av90smax", "std90smax"),
    ("p75", "smax", "av75smax", "std75smax"),
    ("p50", "smax", "av50smax", "std50smax"),
    ("p25", "p75", "av2575", "std2575"),
    ("smin", "p50", "avsmin50", "stdsmin50"),
    ("smin", "p25", "avsmin25", "stdsmin25"),
    ("smin", "p10", "avsmin10", "stdsmin10"),
)

AMPLITUDE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("smax", "smin", "ampsmaxsmin"),
    ("p75", "p25", "amp7525"),
    ("smax", "p75", "ampsmax75"),
    ("smax", "p50", "ampsmax50"),
    ("p50", "smin", "amp50smin"),
    ("p25", "smin", "amp25smin"),
)

INTERVAL_AND_AMP_NAMES: tuple[str, ...] = (
    tuple(name for _, _, av, st in INTERVAL_SPECS for name in (av, st))
    + tuple(amp for _, _, amp in AMPLITUDE_SPECS)
)

SELF_METRIC_NAMES: tuple[str, ...] = ("smax", "smin", "p10", "p25", "p50", "p75", "p90") + INTERVAL_AND_AMP_NAMES
VI_RANKED_BASE_NAMES: tuple[str, ...] = ("p10", "p25", "p50", "p75", "p90", "smax", "smin") + INTERVAL_AND_AMP_NAMES

# Exact int64 moments and exact int64 sqrt rounding are overflow-free for <=16-bit inputs up to T=40000.
EXACT_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.uint16)
EXACT_INT_MAX_T = 40000
INT64_SORT_SENTINEL = 1 << 30

COMPILED_METRICS_CACHE: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}


def all_metric_names(vi_name: str = "NDVI") -> tuple[str, ...]:
    """Return all 54 metric names (27 self-ranked + 27 VI-ranked)."""
    return SELF_METRIC_NAMES + tuple(f"{m}.{vi_name}" for m in VI_RANKED_BASE_NAMES)


def valid_metric_mask(x: torch.Tensor, invalid_vals: tuple[int | float, ...]) -> torch.Tensor:
    x_cmp = x.to(torch.int32) if x.dtype == torch.uint16 else x
    mask = torch.isfinite(x_cmp) if x_cmp.is_floating_point() else torch.ones(x_cmp.shape, dtype=torch.bool, device=x_cmp.device)
    for bad in invalid_vals:
        if not x_cmp.is_floating_point() and isinstance(bad, float):
            if bad != bad or not float(bad).is_integer():
                continue
            bad_cmp: int | float = int(bad)
        elif x_cmp.is_floating_point() and isinstance(bad, float) and bad != bad:
            continue
        else:
            bad_cmp = float(bad) if x_cmp.is_floating_point() else bad
        mask = mask & (x_cmp != bad_cmp)
    return mask


def gather_cols_2d(matrix: torch.Tensor, col_idx: torch.Tensor) -> torch.Tensor:
    """Gather ``matrix[row, col_idx[row]]`` without Apple MPS int64->float32 gather truncation."""
    if matrix.device.type == "mps" and matrix.dtype == torch.int64:
        row_idx = torch.arange(matrix.shape[0], dtype=torch.int64, device=matrix.device)
        return matrix[row_idx, col_idx]
    return matrix.gather(1, col_idx.unsqueeze(1)).squeeze(1)


def round_to_int16_masked(
    val: torch.Tensor,
    ok: torch.Tensor,
    *,
    nd_i16: torch.Tensor,
    min_i16: int,
    max_i16: int,
) -> torch.Tensor:
    if val.is_floating_point():
        clamped = torch.round(torch.where(ok, val, 0.0)).clamp(float(min_i16), float(max_i16)).to(torch.int16)
    else:
        clamped = torch.where(ok, val, 0).clamp(min_i16, max_i16).to(torch.int16)
    return torch.where(ok, clamped, nd_i16)


def prefix_moments_int(
    vals_i64: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact int64 prefix sums ``(P0, P1, P2)`` of shape ``(N, T + 1)``."""
    v = torch.where(valid, vals_i64, 0)
    p0 = F.pad(valid.to(torch.int64).cumsum(dim=-1), (1, 0))
    p1 = F.pad(v.cumsum(dim=-1), (1, 0))
    p2 = F.pad((v * v).cumsum(dim=-1), (1, 0))
    return p0, p1, p2


def slice_mean_std_int(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    left: torch.Tensor,
    right_excl: torch.Tensor,
    valid_pair: torch.Tensor,
    *,
    nd_i16: torch.Tensor,
    min_i16: int,
    max_i16: int,
    f_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = gather_cols_2d(p0, right_excl) - gather_cols_2d(p0, left)
    s1 = gather_cols_2d(p1, right_excl) - gather_cols_2d(p1, left)
    s2 = gather_cols_2d(p2, right_excl) - gather_cols_2d(p2, left)

    has_data = valid_pair & (k >= 1)
    k_safe = k.clamp(min=1)

    neg = s1 < 0
    a1 = s1.abs()
    q_av = a1 // k_safe
    r2 = 2 * (a1 - q_av * k_safe)
    q_av = q_av + ((r2 > k_safe) | ((r2 == k_safe) & ((q_av & 1) == 1))).to(torch.int64)
    av_i64 = torch.where(neg, -q_av, q_av)

    num = k * s2 - s1 * s1
    denom = (k * (k - 1)).clamp(min=1)
    has_std = k >= 2
    std_est = (
        torch.where(has_std, torch.round(torch.sqrt(num.to(f_dtype) / denom.to(f_dtype))), 0.0)
        .clamp(0.0, float(max_i16))
        .to(torch.int64)
    )
    lhs = 4 * num
    hi_thr = denom * (2 * std_est + 1) * (2 * std_est + 1)
    lo_thr = denom * (2 * std_est - 1) * (2 * std_est - 1)
    inc = has_std & (std_est < max_i16) & ((lhs > hi_thr) | ((lhs == hi_thr) & ((std_est & 1) == 1)))
    dec = has_std & (std_est > 0) & ((lhs < lo_thr) | ((lhs == lo_thr) & ((std_est & 1) == 1)))
    std_i64 = torch.where(has_std, std_est + inc.to(torch.int64) - dec.to(torch.int64), 0)

    av_out = round_to_int16_masked(av_i64, has_data, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
    std_out = round_to_int16_masked(std_i64, has_data, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
    return av_out, std_out


def prefix_moments_float(
    vals_f: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Midpoint-shifted float prefix sums ``(P0, P1, P2, shift)`` for float or long stacks."""
    any_valid = valid.any(dim=-1, keepdim=True)
    inf_val = torch.tensor(float("inf"), dtype=vals_f.dtype, device=vals_f.device)
    v_min = torch.where(valid, vals_f, inf_val).amin(dim=-1, keepdim=True)
    v_max = torch.where(valid, vals_f, -inf_val).amax(dim=-1, keepdim=True)
    shift = torch.where(any_valid, v_min + 0.5 * (v_max - v_min), 0.0)

    u = torch.where(valid, vals_f - shift, 0.0)
    p0 = F.pad(valid.to(torch.int64).cumsum(dim=-1), (1, 0))
    p1 = F.pad(u.cumsum(dim=-1), (1, 0))
    p2 = F.pad((u * u).cumsum(dim=-1), (1, 0))
    return p0, p1, p2, shift.squeeze(1)


def slice_mean_std_float(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    shift: torch.Tensor,
    left: torch.Tensor,
    right_excl: torch.Tensor,
    valid_pair: torch.Tensor,
    *,
    nd_i16: torch.Tensor,
    min_i16: int,
    max_i16: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = gather_cols_2d(p0, right_excl) - gather_cols_2d(p0, left)
    s1 = gather_cols_2d(p1, right_excl) - gather_cols_2d(p1, left)
    s2 = gather_cols_2d(p2, right_excl) - gather_cols_2d(p2, left)

    has_data = valid_pair & (k >= 1)
    kf = k.clamp(min=1).to(s1.dtype)
    mean_u = s1 / kf
    av_f = mean_u + shift

    var_num = (s2 - kf * mean_u * mean_u).clamp(min=0.0)
    denom = (k - 1).clamp(min=1).to(s1.dtype)
    std_f = torch.where(k >= 2, torch.sqrt(var_num / denom), 0.0)

    av_out = round_to_int16_masked(av_f, has_data, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
    std_out = round_to_int16_masked(std_f, has_data, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
    return av_out, std_out


def self_metrics_2d(
    x_nt: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
) -> torch.Tensor:
    """Compute 27 self-ranked metrics on a 2D ``(N, T)`` tensor -> ``(27, N)`` int16."""
    n_pix, t_len = x_nt.shape
    dev = x_nt.device
    f_dtype = float_dtype_for_device(dev)
    nd_i16 = torch.tensor(out_nodata, dtype=torch.int16, device=dev)
    min_i16 = -32767 if out_nodata == -32768 else -32768
    max_i16 = 32766 if out_nodata == 32767 else 32767

    if t_len == 0:
        return torch.full((27, n_pix), out_nodata, dtype=torch.int16, device=dev)

    valid = valid_metric_mask(x_nt, invalid_vals)
    n_valid = valid.sum(dim=-1)
    n_safe = n_valid.clamp(min=1)
    has_1 = n_valid >= 1
    has_2 = n_valid >= 2

    exact_int = (x_nt.dtype in EXACT_INT_DTYPES) and (t_len <= EXACT_INT_MAX_T)
    if exact_int:
        x_i64 = x_nt.to(torch.int64)
        sorted_vals, _ = torch.sort(torch.where(valid, x_i64, INT64_SORT_SENTINEL), dim=-1)
        sorted_valid = torch.arange(t_len, device=dev).unsqueeze(0) < n_valid.unsqueeze(1)
        p0, p1, p2 = prefix_moments_int(sorted_vals, sorted_valid)
        shift: torch.Tensor | None = None
    else:
        x_f = x_nt.to(f_dtype)
        inf_t = torch.tensor(float("inf"), dtype=f_dtype, device=dev)
        sorted_vals, _ = torch.sort(torch.where(valid, x_f, inf_t), dim=-1)
        sorted_valid = torch.arange(t_len, device=dev).unsqueeze(0) < n_valid.unsqueeze(1)
        p0, p1, p2, shift = prefix_moments_float(sorted_vals, sorted_valid)

    idx_smax = (n_valid - 2).clamp(min=0)
    idx_smin = torch.full((n_pix,), 1 if t_len >= 2 else 0, dtype=torch.int64, device=dev)

    anchor_vals: dict[str, torch.Tensor] = {
        "smax": gather_cols_2d(sorted_vals, idx_smax),
        "smin": gather_cols_2d(sorted_vals, idx_smin),
    }
    anchor_ok: dict[str, torch.Tensor] = {"smax": has_2, "smin": has_2}

    for pname, q in PERCENTILES:
        k_idx = torch.round((n_safe - 1).to(f_dtype) * (q / 100.0)).to(torch.int64)
        anchor_vals[pname] = gather_cols_2d(sorted_vals, k_idx)
        anchor_ok[pname] = has_1

    results: list[torch.Tensor] = [
        round_to_int16_masked(anchor_vals[name], anchor_ok[name], nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
        for name in ("smax", "smin", "p10", "p25", "p50", "p75", "p90")
    ]

    for k_lo, k_hi, _, _ in INTERVAL_SPECS:
        pair_ok = anchor_ok[k_lo] & anchor_ok[k_hi]
        v_a = torch.where(pair_ok, anchor_vals[k_lo], 0)
        v_b = torch.where(pair_ok, anchor_vals[k_hi], 0)
        lo_v = torch.minimum(v_a, v_b)
        hi_v = torch.maximum(v_a, v_b)

        left = torch.minimum(torch.searchsorted(sorted_vals, lo_v.unsqueeze(1), right=False).squeeze(1), n_valid)
        right_excl = torch.minimum(torch.searchsorted(sorted_vals, hi_v.unsqueeze(1), right=True).squeeze(1), n_valid)

        if exact_int:
            av_t, std_t = slice_mean_std_int(
                p0, p1, p2, left, right_excl, pair_ok,
                nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16, f_dtype=f_dtype,
            )
        else:
            av_t, std_t = slice_mean_std_float(
                p0, p1, p2, shift, left, right_excl, pair_ok,  # type: ignore[arg-type]
                nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16,
            )
        results.extend((av_t, std_t))

    for k_hi, k_lo, _ in AMPLITUDE_SPECS:
        pair_ok = anchor_ok[k_hi] & anchor_ok[k_lo]
        hi_r = torch.round(anchor_vals[k_hi]) if anchor_vals[k_hi].is_floating_point() else anchor_vals[k_hi]
        lo_r = torch.round(anchor_vals[k_lo]) if anchor_vals[k_lo].is_floating_point() else anchor_vals[k_lo]
        results.append(
            round_to_int16_masked(hi_r - lo_r, pair_ok, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
        )

    return torch.stack(results, dim=0)


@dataclass
class ViRankIndex:
    order: torch.Tensor
    n_valid: torch.Tensor
    anchor_idx: dict[str, torch.Tensor]


def build_vi_rank_2d(vi_nt: torch.Tensor, vi_invalid: tuple[float, ...]) -> ViRankIndex:
    n_pix, t_len = vi_nt.shape
    dev = vi_nt.device
    f_dtype = float_dtype_for_device(dev)

    valid = valid_metric_mask(vi_nt, vi_invalid)
    n_valid = valid.sum(dim=-1)
    n_safe = n_valid.clamp(min=1)

    if t_len == 0:
        empty_order = torch.empty((n_pix, 0), dtype=torch.int64, device=dev)
        neg1 = torch.full((n_pix,), -1, dtype=torch.int64, device=dev)
        anchor_idx = {k: neg1 for k in ("p10", "p25", "p50", "p75", "p90", "smax", "smin")}
        return ViRankIndex(order=empty_order, n_valid=n_valid, anchor_idx=anchor_idx)

    if vi_nt.dtype in EXACT_INT_DTYPES:
        key = torch.where(valid, vi_nt.to(torch.int64), INT64_SORT_SENTINEL)
    else:
        inf_t = torch.tensor(float("inf"), dtype=f_dtype, device=dev)
        key = torch.where(valid, vi_nt.to(f_dtype), inf_t)

    order = torch.argsort(key, dim=-1, stable=True)

    anchor_idx: dict[str, torch.Tensor] = {}
    for pname, q in PERCENTILES:
        k_idx = torch.round((n_safe - 1).to(f_dtype) * (q / 100.0)).to(torch.int64)
        anchor_idx[pname] = torch.where(n_valid > 0, k_idx, -1)
    anchor_idx["smax"] = torch.where(n_valid >= 2, n_valid - 2, -1)
    anchor_idx["smin"] = torch.where(n_valid >= 2, 1, -1)
    return ViRankIndex(order=order, n_valid=n_valid, anchor_idx=anchor_idx)


def vi_ranked_metrics_2d(
    band_nt: torch.Tensor,
    vi_rank: ViRankIndex,
    band_invalid: tuple[float, ...],
    out_nodata: int,
) -> torch.Tensor:
    """Compute 27 VI-ranked metrics on a 2D ``(N, T)`` band tensor -> ``(27, N)`` int16."""
    n_pix, t_len = band_nt.shape
    dev = band_nt.device
    f_dtype = float_dtype_for_device(dev)
    nd_i16 = torch.tensor(out_nodata, dtype=torch.int16, device=dev)
    min_i16 = -32767 if out_nodata == -32768 else -32768
    max_i16 = 32766 if out_nodata == 32767 else 32767

    if t_len == 0:
        return torch.full((27, n_pix), out_nodata, dtype=torch.int16, device=dev)

    band_valid = valid_metric_mask(band_nt, band_invalid)
    row_ok = band_valid.any(dim=-1) & (vi_rank.n_valid > 0)

    exact_int = (band_nt.dtype in EXACT_INT_DTYPES) and (t_len <= EXACT_INT_MAX_T)
    band_gather_src = band_nt.to(torch.int32) if band_nt.dtype == torch.uint16 else band_nt
    if band_gather_src.device.type == "mps" and band_gather_src.dtype == torch.int64:
        row_idx = torch.arange(n_pix, dtype=torch.int64, device=dev).unsqueeze(1)
        ord_band = band_gather_src[row_idx, vi_rank.order]
    else:
        ord_band = band_gather_src.gather(1, vi_rank.order)
    ord_valid = band_valid.gather(1, vi_rank.order)

    if exact_int:
        ord_vals = ord_band.to(torch.int64)
        p0, p1, p2 = prefix_moments_int(ord_vals, ord_valid)
        shift: torch.Tensor | None = None
    else:
        ord_vals = ord_band.to(f_dtype)
        p0, p1, p2, shift = prefix_moments_float(ord_vals, ord_valid)

    anchor_i16: dict[str, torch.Tensor] = {}
    anchor_ok: dict[str, torch.Tensor] = {}
    results: list[torch.Tensor] = []

    for aname in ("p10", "p25", "p50", "p75", "p90", "smax", "smin"):
        idx = vi_rank.anchor_idx[aname]
        idx_ok = row_ok & (idx >= 0)
        idx_safe = idx.clamp(min=0)
        v_raw = gather_cols_2d(ord_vals, idx_safe)
        v_is_valid = ord_valid.gather(1, idx_safe.unsqueeze(1)).squeeze(1)
        ok = idx_ok & v_is_valid
        out_t = round_to_int16_masked(v_raw, ok, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16)
        anchor_i16[aname] = out_t
        anchor_ok[aname] = ok
        results.append(out_t)

    for k_lo, k_hi, _, _ in INTERVAL_SPECS:
        i_a = vi_rank.anchor_idx[k_lo]
        i_b = vi_rank.anchor_idx[k_hi]
        pair_ok = row_ok & (i_a >= 0) & (i_b >= 0)
        ia_safe = i_a.clamp(min=0)
        ib_safe = i_b.clamp(min=0)
        left = torch.minimum(ia_safe, ib_safe)
        right_excl = torch.maximum(ia_safe, ib_safe) + 1

        if exact_int:
            av_t, std_t = slice_mean_std_int(
                p0, p1, p2, left, right_excl, pair_ok,
                nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16, f_dtype=f_dtype,
            )
        else:
            av_t, std_t = slice_mean_std_float(
                p0, p1, p2, shift, left, right_excl, pair_ok,  # type: ignore[arg-type]
                nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16,
            )
        results.extend((av_t, std_t))

    for k_hi, k_lo, _ in AMPLITUDE_SPECS:
        pair_ok = anchor_ok[k_hi] & anchor_ok[k_lo]
        diff = anchor_i16[k_hi].to(torch.int32) - anchor_i16[k_lo].to(torch.int32)
        results.append(round_to_int16_masked(diff, pair_ok, nd_i16=nd_i16, min_i16=min_i16, max_i16=max_i16))

    return torch.stack(results, dim=0)


def get_self_metrics_runner(
    *,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    device: torch.device,
    compile_mode: str | None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    if not compile_mode:
        return lambda b_nt: self_metrics_2d(b_nt, invalid_vals, out_nodata)
    key = ("self", device.type, compile_mode, invalid_vals, out_nodata)
    runner = COMPILED_METRICS_CACHE.get(key)
    if runner is None:
        def kernel(b_nt: torch.Tensor) -> torch.Tensor:
            return self_metrics_2d(b_nt, invalid_vals, out_nodata)

        runner = maybe_compile(kernel, compile_mode=compile_mode, device=device)
        COMPILED_METRICS_CACHE[key] = runner
    return runner


def compute_metrics_for_bands(
    bands: Mapping[str, torch.Tensor | np.ndarray],
    vi_stack: torch.Tensor | np.ndarray | None = None,
    *,
    band_invalid: int | float | Iterable[int | float] | None = (-9999, -32768),
    vi_invalid: int | float | Iterable[int | float] | None = (-32768,),
    vi_name: str = "NDVI",
    out_nodata: int = -32768,
    tile_chunk_rows: int | None = 1024,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
    return_cpu: bool = True,
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Compute 54 (or 27) metrics for multiple 3D ``(T, H, W)`` bands sharing one VI sort per chunk."""
    if not bands:
        raise ValueError("bands mapping must not be empty")

    band_tensors = {k: as_device_tensor(v) for k, v in bands.items()}
    first = next(iter(band_tensors.values()))
    if first.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) band stacks, got shape {tuple(first.shape)}")
    t_len, h, w = first.shape
    for name, ten in band_tensors.items():
        if ten.shape != (t_len, h, w):
            raise ValueError(f"Band {name!r} has shape {tuple(ten.shape)}, expected {(t_len, h, w)}")

    v_src = None
    if vi_stack is not None:
        v_src = as_device_tensor(vi_stack)
        if v_src.shape != (t_len, h, w):
            raise ValueError(f"vi_stack has shape {tuple(v_src.shape)}, expected {(t_len, h, w)}")

    dev = first.device if device is None else resolve_device(device)
    b_inv = normalize_invalid_values(band_invalid)
    v_inv = normalize_invalid_values(vi_invalid)

    n_metrics = 54 if v_src is not None else 27
    names = all_metric_names(vi_name) if v_src is not None else SELF_METRIC_NAMES
    out_dev = torch.device("cpu") if return_cpu else dev

    outputs = {
        name: torch.empty((n_metrics, h, w), dtype=torch.int16, device=out_dev)
        for name in band_tensors
    }
    if h == 0 or w == 0:
        return outputs, names

    self_runner = get_self_metrics_runner(
        invalid_vals=b_inv, out_nodata=out_nodata, device=dev, compile_mode=compile_mode
    )

    chunk_rows = h if (tile_chunk_rows is None or tile_chunk_rows <= 0 or tile_chunk_rows >= h) else int(tile_chunk_rows)
    for y0 in range(0, h, chunk_rows):
        y1 = min(y0 + chunk_rows, h)
        rows = y1 - y0
        vr: ViRankIndex | None = None
        if v_src is not None:
            v_nt = as_device_tensor(v_src[:, y0:y1, :], device=dev).reshape(t_len, rows * w).transpose(0, 1).contiguous()
            vr = build_vi_rank_2d(v_nt, v_inv)

        for name, ten in band_tensors.items():
            b_nt = as_device_tensor(ten[:, y0:y1, :], device=dev).reshape(t_len, rows * w).transpose(0, 1).contiguous()
            self_m = self_runner(b_nt)
            if vr is not None:
                vi_m = vi_ranked_metrics_2d(b_nt, vr, b_inv, out_nodata)
                chunk_out = torch.cat([self_m, vi_m], dim=0).reshape(54, rows, w)
            else:
                chunk_out = self_m.reshape(27, rows, w)
            outputs[name][:, y0:y1, :] = chunk_out.to(out_dev)

    return outputs, names


def compute_all_metrics(
    band_stack: torch.Tensor | np.ndarray,
    vi_stack: torch.Tensor | np.ndarray | None = None,
    *,
    band_invalid: int | float | Iterable[int | float] | None = (-9999, -32768),
    vi_invalid: int | float | Iterable[int | float] | None = (-32768,),
    vi_name: str = "NDVI",
    out_nodata: int = -32768,
    tile_chunk_rows: int | None = None,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Compute all 54 metrics (27 self + 27 VI-ranked), or 27 self metrics if ``vi_stack is None``."""
    b_src = as_device_tensor(band_stack)
    if b_src.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (T, N) or 3D (T, H, W) stack, got shape {tuple(b_src.shape)}")

    if b_src.ndim == 2:
        t_len, n_pix = b_src.shape
        if vi_stack is not None:
            v_2d = as_device_tensor(vi_stack)
            if v_2d.shape != (t_len, n_pix):
                raise ValueError(f"vi_stack has shape {tuple(v_2d.shape)}, expected {(t_len, n_pix)}")
            v_3d: torch.Tensor | None = v_2d.reshape(t_len, 1, n_pix)
        else:
            v_3d = None
        out_dict, names = compute_metrics_for_bands(
            {"band": b_src.reshape(t_len, 1, n_pix)},
            vi_stack=v_3d,
            band_invalid=band_invalid,
            vi_invalid=vi_invalid,
            vi_name=vi_name,
            out_nodata=out_nodata,
            tile_chunk_rows=1,
            device=device,
            compile_mode=compile_mode,
            return_cpu=False,
        )
        return out_dict["band"].squeeze(1), names

    out_dict, names = compute_metrics_for_bands(
        {"band": b_src},
        vi_stack=vi_stack,
        band_invalid=band_invalid,
        vi_invalid=vi_invalid,
        vi_name=vi_name,
        out_nodata=out_nodata,
        tile_chunk_rows=tile_chunk_rows,
        device=device,
        compile_mode=compile_mode,
        return_cpu=False,
    )
    return out_dict["band"], names


def compute_self_metrics(
    stack: torch.Tensor | np.ndarray,
    *,
    invalid_values: int | float | Iterable[int | float] | None = (-9999, -32768),
    out_nodata: int = -32768,
    tile_chunk_rows: int | None = None,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Compute the 27 self-ranked temporal metrics for a ``(T, H, W)`` or ``(T, N)`` stack."""
    return compute_all_metrics(
        stack,
        vi_stack=None,
        band_invalid=invalid_values,
        out_nodata=out_nodata,
        tile_chunk_rows=tile_chunk_rows,
        device=device,
        compile_mode=compile_mode,
    )
