from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from awards.compute.device import (
    as_device_tensor,
    float_dtype_for_device,
    maybe_compile,
    normalize_invalid_values,
    resolve_device,
)

logger = logging.getLogger(__name__)

ALL_VI_NAMES: tuple[str, ...] = (
    "NBR",
    "NDTI",
    "NDVI",
    "NDWI",
    "NDBI",
    "NDSI",
    "EVI",
    "SAVI",
    "REP",
    "IRECI",
    "NIRv",
    "SWSW",
)

DEFAULT_VI_NAMES: tuple[str, ...] = (
    "NDVI",
    "NDWI",
    "EVI",
    "SAVI",
    "REP",
    "NIRv",
    "SWSW",
)

CANONICAL_VI_LOOKUP: dict[str, str] = {name.lower(): name for name in ALL_VI_NAMES}

VI_REQUIRED_ROLES: dict[str, tuple[str, ...]] = {
    "NDVI": ("red", "nir"),
    "NDWI": ("nir", "swir1"),
    "NDSI": ("green", "swir1"),
    "NDBI": ("nir", "swir1"),
    "NBR": ("nir", "swir2"),
    "SWSW": ("swir1", "swir2"),
    "NDTI": ("swir1", "swir2"),
    "EVI": ("blue", "red", "nir"),
    "SAVI": ("red", "nir"),
    "NIRv": ("red", "nir"),
    "IRECI": ("red", "re1", "re2", "re3"),
    "REP": ("red", "re1", "re2", "re3"),
}

BASE_ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "blue": ("Blue", "B02", "NBAR_B02", "blue"),
    "green": ("Green", "B03", "NBAR_B03", "green"),
    "red": ("Red", "B04", "NBAR_B04", "red"),
    "re1": ("RedEdge1", "B05", "NBAR_B05", "re1"),
    "re2": ("RedEdge2", "B06", "NBAR_B06", "re2"),
    "re3": ("RedEdge3", "B07", "NBAR_B07", "re3"),
    "swir1": ("Swir1", "B11", "NBAR_B11", "swir1"),
    "swir2": ("Swir2", "B12", "NBAR_B12", "swir2"),
}

ROLE_ALIASES_BROAD_NIR: dict[str, tuple[str, ...]] = {
    **BASE_ROLE_ALIASES,
    "nir": ("Nir", "B08", "NBAR_B08", "nir"),
}

ROLE_ALIASES_NNIR: dict[str, tuple[str, ...]] = {
    **BASE_ROLE_ALIASES,
    "nir": ("Nnir", "B8A", "NBAR_B8A", "nnir"),
}

COMPILED_VI_CACHE: dict[tuple[str, str, str, tuple[float, ...], int], Callable[..., torch.Tensor]] = {}


def canonical_vi_name(name: str) -> str:
    """Normalize a VI name (case-insensitively) to its canonical name."""
    key = name.strip().lower()
    if key.startswith("nbar_"):
        key = key[5:]
    if key not in CANONICAL_VI_LOOKUP:
        raise ValueError(f"Unknown VI {name!r}; expected one of {ALL_VI_NAMES}")
    return CANONICAL_VI_LOOKUP[key]


def resolve_band_roles(bands: Mapping[str, Any], *, use_nnir: bool = False) -> dict[str, Any]:
    """Map HLS, Sentinel-2, or generic band names to logical VI roles."""
    alias_table = ROLE_ALIASES_NNIR if use_nnir else ROLE_ALIASES_BROAD_NIR
    lower_map: dict[str, Any] = {}
    for k, v in bands.items():
        lower_map.setdefault(k.lower(), v)

    resolved: dict[str, Any] = {}
    for role, candidates in alias_table.items():
        matched = False
        for cand in candidates:
            if cand in bands:
                resolved[role] = bands[cand]
                matched = True
                break
        if matched:
            continue
        for cand in candidates:
            low = cand.lower()
            if low in lower_map:
                resolved[role] = lower_map[low]
                break
    return resolved


def valid_band_mask(tensors: Sequence[torch.Tensor], invalid_vals: tuple[int | float, ...]) -> torch.Tensor:
    first = tensors[0]
    mask = (
        torch.isfinite(first)
        if first.is_floating_point()
        else torch.ones(first.shape, dtype=torch.bool, device=first.device)
    )
    for t in tensors[1:]:
        if t.is_floating_point():
            mask = mask & torch.isfinite(t)
    for bad in invalid_vals:
        for t in tensors:
            t_cmp = t.to(torch.int32) if t.dtype == torch.uint16 else t
            if not t_cmp.is_floating_point() and isinstance(bad, float):
                if bad != bad or not float(bad).is_integer():
                    continue
                bad_cmp: int | float = int(bad)
            elif t_cmp.is_floating_point() and isinstance(bad, float) and bad != bad:
                continue
            else:
                bad_cmp = float(bad) if t_cmp.is_floating_point() else bad
            mask = mask & (t_cmp != bad_cmp)
    return mask


def quantize_vi(
    val: torch.Tensor,
    valid: torch.Tensor,
    *,
    min_val: float = -1.0,
    max_val: float = 1.0,
    scale_factor: float = 10000.0,
    out_nodata: int = -32768,
) -> torch.Tensor:
    in_range = valid & torch.isfinite(val) & (val >= min_val) & (val <= max_val)
    scaled = torch.round(torch.where(in_range, val * scale_factor, 0.0)).to(torch.int16)
    nodata_t = torch.tensor(out_nodata, dtype=torch.int16, device=val.device)
    return torch.where(in_range, scaled, nodata_t)


def normalized_difference(
    a: torch.Tensor,
    b: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((a, b), invalid_vals)
    af = a.to(f_dtype)
    bf = b.to(f_dtype)
    den = af + bf
    ok = valid & (den != 0.0)
    safe_den = torch.where(ok, den, 1.0)
    return quantize_vi((af - bf) / safe_den, ok, min_val=-1.0, max_val=1.0, scale_factor=10000.0, out_nodata=out_nodata)


def calc_evi(
    blue: torch.Tensor,
    red: torch.Tensor,
    nir: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((blue, red, nir), invalid_vals)
    bf = blue.to(f_dtype)
    rf = red.to(f_dtype)
    nf = nir.to(f_dtype)
    # Exact DN-unit algebra avoids binary-inexact 0.0001 scaling errors on den == 0 and |EVI| == 1.0.
    num = 2.5 * (nf - rf)
    den = nf + 6.0 * rf - 7.5 * bf + 10000.0
    ok = valid & (den != 0.0)
    safe_den = torch.where(ok, den, 1.0)
    return quantize_vi(num / safe_den, ok, min_val=-1.0, max_val=1.0, scale_factor=10000.0, out_nodata=out_nodata)


def calc_savi(
    red: torch.Tensor,
    nir: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((red, nir), invalid_vals)
    rf = red.to(f_dtype)
    nf = nir.to(f_dtype)
    num = 1.5 * (nf - rf)
    den = nf + rf + 5000.0
    ok = valid & (den != 0.0)
    safe_den = torch.where(ok, den, 1.0)
    return quantize_vi(num / safe_den, ok, min_val=-1.0, max_val=1.0, scale_factor=10000.0, out_nodata=out_nodata)


def calc_nirv(
    red: torch.Tensor,
    nir: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((red, nir), invalid_vals)
    rf = red.to(f_dtype)
    nf = nir.to(f_dtype)
    den = nf + rf
    ok = valid & (den != 0.0)
    safe_den = torch.where(ok, den, 1.0)
    val = ((nf - rf) / safe_den) * (nf / 10000.0)
    return quantize_vi(val, ok, min_val=-1.0, max_val=1.0, scale_factor=10000.0, out_nodata=out_nodata)


EXACT_IRECI_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.uint16)


def calc_ireci(
    red: torch.Tensor,
    re1: torch.Tensor,
    re2: torch.Tensor,
    re3: torch.Tensor,
    invalid_vals: tuple[int | float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((red, re1, re2, re3), invalid_vals)
    if all(t.dtype in EXACT_IRECI_DTYPES for t in (red, re1, re2, re3)):
        r_i = red.to(torch.int64)
        e1_i = re1.to(torch.int64)
        e2_i = re2.to(torch.int64)
        e3_i = re3.to(torch.int64)
        num = (e3_i - r_i) * e2_i
        abs_e1 = e1_i.abs()
        in_range = valid & (e1_i != 0) & (e2_i != 0) & (num.abs() <= 30000 * abs_e1)
        neg = (num < 0) ^ (e1_i < 0)
        an = torch.where(in_range, num.abs(), 0)
        ad = torch.where(in_range, abs_e1, 1)
        q = torch.div(an, ad, rounding_mode="floor")
        rem = an - q * ad
        two_rem = rem * 2
        round_up = (two_rem > ad) | ((two_rem == ad) & ((q & 1) == 1))
        mag = q + round_up.to(torch.int64)
        signed = torch.where(neg, -mag, mag).to(torch.int16)
        nd_t = torch.tensor(out_nodata, dtype=torch.int16, device=red.device)
        return torch.where(in_range, signed, nd_t)

    rf = red.to(f_dtype)
    e1 = re1.to(f_dtype)
    e2 = re2.to(f_dtype)
    e3 = re3.to(f_dtype)
    ok = valid & (e1 != 0.0) & (e2 != 0.0)
    safe_e1 = torch.where(ok, e1, 1.0)
    val = ((e3 - rf) * e2) / (10000.0 * safe_e1)
    return quantize_vi(val, ok, min_val=-3.0, max_val=3.0, scale_factor=10000.0, out_nodata=out_nodata)


def calc_rep(
    red: torch.Tensor,
    re1: torch.Tensor,
    re2: torch.Tensor,
    re3: torch.Tensor,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    f_dtype: torch.dtype,
) -> torch.Tensor:
    valid = valid_band_mask((red, re1, re2, re3), invalid_vals)
    rf = red.to(f_dtype)
    e1 = re1.to(f_dtype)
    e2 = re2.to(f_dtype)
    e3 = re3.to(f_dtype)
    den = e2 - e1
    ok = valid & (den != 0.0)
    safe_den = torch.where(ok, den, 1.0)
    val = 705.0 + 35.0 * (((e3 + rf) * 0.5 - e1) / safe_den)
    return quantize_vi(val, ok, min_val=0.0, max_val=10000.0, scale_factor=1.0, out_nodata=out_nodata)


VI_SPECS: dict[str, tuple[tuple[str, ...], Callable[..., torch.Tensor]]] = {
    "NDVI": (("nir", "red"), normalized_difference),
    "NDWI": (("nir", "swir1"), normalized_difference),
    "NDSI": (("green", "swir1"), normalized_difference),
    "NDBI": (("swir1", "nir"), normalized_difference),
    "NBR": (("nir", "swir2"), normalized_difference),
    "SWSW": (("swir1", "swir2"), normalized_difference),
    "NDTI": (("swir1", "swir2"), normalized_difference),
    "EVI": (("blue", "red", "nir"), calc_evi),
    "SAVI": (("red", "nir"), calc_savi),
    "NIRv": (("red", "nir"), calc_nirv),
    "IRECI": (("red", "re1", "re2", "re3"), calc_ireci),
    "REP": (("red", "re1", "re2", "re3"), calc_rep),
}


def get_vi_runner(
    vi_name: str,
    *,
    device: torch.device,
    invalid_vals: tuple[float, ...],
    out_nodata: int,
    compile_mode: str | None,
) -> Callable[..., torch.Tensor]:
    _, calc_fn = VI_SPECS[vi_name]
    f_dtype = float_dtype_for_device(device)
    if not compile_mode:
        return lambda *args: calc_fn(*args, invalid_vals, out_nodata, f_dtype)

    cache_key = (vi_name, device.type, compile_mode, invalid_vals, out_nodata)
    runner = COMPILED_VI_CACHE.get(cache_key)
    if runner is None:
        def kernel(*args: torch.Tensor) -> torch.Tensor:
            return calc_fn(*args, invalid_vals, out_nodata, f_dtype)

        runner = maybe_compile(kernel, compile_mode=compile_mode, device=device)
        COMPILED_VI_CACHE[cache_key] = runner
    return runner


def compute_vis(
    bands: Mapping[str, torch.Tensor | np.ndarray],
    vi_list: Sequence[str] = DEFAULT_VI_NAMES,
    *,
    nodata: int | float | Iterable[int | float] | None = (-9999, -32768),
    out_nodata: int = -32768,
    use_nnir: bool = False,
    skip_missing_bands: bool = False,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
) -> dict[str, torch.Tensor]:
    """Compute multiple Vegetation Indices in one pass over shared band tensors."""
    if len(vi_list) == 0:
        raise ValueError("vi_list must not be empty")

    # Preserve order while deduplicating canonical names.
    canon_list = list(dict.fromkeys(canonical_vi_name(v) for v in vi_list))
    roles = resolve_band_roles(bands, use_nnir=use_nnir)

    needed_roles: list[str] = []
    seen_roles: set[str] = set()
    runnable: list[str] = []
    for vi_name in canon_list:
        req = VI_REQUIRED_ROLES[vi_name]
        missing = [r for r in req if r not in roles]
        if missing:
            if skip_missing_bands:
                logger.warning("Skipping VI %s: missing required band role(s) %s", vi_name, missing)
                continue
            raise KeyError(
                f"VI {vi_name!r} requires band roles {req}, missing {missing} "
                f"(available keys: {sorted(bands.keys())})"
            )
        runnable.append(vi_name)
        for r in req:
            if r not in seen_roles:
                seen_roles.add(r)
                needed_roles.append(r)

    if not runnable:
        return {}

    if device is None:
        first_val = roles[needed_roles[0]]
        dev = first_val.device if isinstance(first_val, torch.Tensor) else torch.device("cpu")
    else:
        dev = resolve_device(device)

    invalid_vals = normalize_invalid_values(nodata)
    role_tensors = {r: as_device_tensor(roles[r], device=dev) for r in needed_roles}

    ref_shape = tuple(role_tensors[needed_roles[0]].shape)
    for r in needed_roles[1:]:
        if tuple(role_tensors[r].shape) != ref_shape:
            raise ValueError(
                f"Band role {r!r} has shape {tuple(role_tensors[r].shape)}, expected {ref_shape}."
            )

    outputs: dict[str, torch.Tensor] = {}
    for vi_name in runnable:
        arg_roles, _ = VI_SPECS[vi_name]
        runner = get_vi_runner(
            vi_name,
            device=dev,
            invalid_vals=invalid_vals,
            out_nodata=out_nodata,
            compile_mode=compile_mode,
        )
        outputs[vi_name] = runner(*(role_tensors[r] for r in arg_roles))
    return outputs


def compute_vi(
    vi_name: str,
    bands: Mapping[str, torch.Tensor | np.ndarray],
    *,
    nodata: int | float | Iterable[int | float] | None = (-9999, -32768),
    out_nodata: int = -32768,
    use_nnir: bool = False,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
) -> torch.Tensor:
    """Compute a single Vegetation Index as an ``int16`` PyTorch tensor."""
    canon = canonical_vi_name(vi_name)
    return compute_vis(
        bands,
        (canon,),
        nodata=nodata,
        out_nodata=out_nodata,
        use_nnir=use_nnir,
        skip_missing_bands=False,
        device=device,
        compile_mode=compile_mode,
    )[canon]
