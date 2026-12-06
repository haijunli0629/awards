from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from awards.common import const
from awards.compute.device import as_device_tensor, float_dtype_for_device, maybe_compile, resolve_device
from awards.compute.s2_preprocess import (
    S2AngleGrids5km,
    fill_angle_grid_5km,
    sample_angle_grid_5km,
)

# Roy et al. (2017) 10-band Sentinel-2 MSI global BRDF kernel weights: (f_iso, f_vol, f_geo)
S2_BRDF_PARAMS: dict[str, tuple[float, float, float]] = {
    "B02": (0.0774, 0.0372, 0.0079),
    "B03": (0.1306, 0.0580, 0.0178),
    "B04": (0.1690, 0.0574, 0.0227),
    "B05": (0.2085, 0.0845, 0.0256),
    "B06": (0.2316, 0.1003, 0.0273),
    "B07": (0.2599, 0.1197, 0.0294),
    "B08": (0.3093, 0.1535, 0.0330),
    "B8A": (0.3093, 0.1535, 0.0330),
    "B11": (0.3430, 0.1154, 0.0453),
    "B12": (0.2658, 0.0639, 0.0387),
}

MAX_VALID_ZENITH_DEG = 85.0
COMPILED_BRDF_CACHE: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}


@dataclass(frozen=True)
class PrecomputedSolar5km:
    """Pre-filled 5 km solar zenith and azimuth (sin, cos) grids shared across a scene's bands."""

    sza_filled: np.ndarray
    saa_sin_filled: np.ndarray
    saa_cos_filled: np.ndarray


def prepare_solar_5km(angle_grids: S2AngleGrids5km) -> PrecomputedSolar5km:
    """Pre-fill the 23x23 solar angle grids once per Sentinel-2 scene."""
    sza_filled = fill_angle_grid_5km(angle_grids.sza)
    saa_rad = np.deg2rad(angle_grids.saa)
    return PrecomputedSolar5km(
        sza_filled=sza_filled,
        saa_sin_filled=fill_angle_grid_5km(np.sin(saa_rad)),
        saa_cos_filled=fill_angle_grid_5km(np.cos(saa_rad)),
    )


def normalize_s2_band_key(band: str) -> str:
    b = band.strip().upper().removeprefix("NBAR_")
    if b not in S2_BRDF_PARAMS:
        raise KeyError(f"No Sentinel-2 BRDF parameters for band {band!r}; expected one of {tuple(S2_BRDF_PARAMS)}")
    return b


def ross_thick_kernel(
    sza_deg: torch.Tensor,
    vza_deg: torch.Tensor,
    raa_deg: torch.Tensor,
) -> torch.Tensor:
    """RossThick volumetric scattering kernel ``K_vol`` (Lucht et al. 2000, Eq. 38)."""
    sza = torch.deg2rad(sza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))
    vza = torch.deg2rad(vza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))
    raa = torch.deg2rad(raa_deg)

    cos_s = torch.cos(sza)
    cos_v = torch.cos(vza)
    cos_pa = (cos_s * cos_v + torch.sin(sza) * torch.sin(vza) * torch.cos(raa)).clamp(-1.0, 1.0)
    pa = torch.acos(cos_pa)
    return ((math.pi * 0.5 - pa) * cos_pa + torch.sin(pa)) / (cos_s + cos_v) - (math.pi * 0.25)


def li_sparse_r_kernel(
    sza_deg: torch.Tensor,
    vza_deg: torch.Tensor,
    raa_deg: torch.Tensor,
) -> torch.Tensor:
    """LiSparseR geometric-optical kernel ``K_geo`` (Lucht et al. 2000, Eqs. 39-44, b=1, r=1, h=2)."""
    # With crown shape ratio b/r = 1, transformed zenith angles equal input zenith angles.
    theta_s = torch.deg2rad(sza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))
    theta_v = torch.deg2rad(vza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))
    raa = torch.deg2rad(raa_deg)

    cos_s = torch.cos(theta_s)
    cos_v = torch.cos(theta_v)
    sin_s = torch.sin(theta_s)
    sin_v = torch.sin(theta_v)
    tan_s = torch.tan(theta_s)
    tan_v = torch.tan(theta_v)
    sec_s = 1.0 / cos_s
    sec_v = 1.0 / cos_v

    cos_r = torch.cos(raa)
    sin_r = torch.sin(raa)

    cos_pa = (cos_s * cos_v + sin_s * sin_v * cos_r).clamp(-1.0, 1.0)
    d_sq = (tan_s * tan_s + tan_v * tan_v - 2.0 * tan_s * tan_v * cos_r).clamp(min=0.0)
    cos_t = (2.0 * torch.sqrt(d_sq + (tan_s * tan_v * sin_r) ** 2) / (sec_s + sec_v)).clamp(max=1.0)
    t = torch.acos(cos_t)
    overlap = (1.0 / math.pi) * (t - torch.sin(t) * cos_t) * (sec_s + sec_v)
    return overlap - sec_s - sec_v + 0.5 * (1.0 + cos_pa) * sec_s * sec_v


def brdf_c_factor_from_trig(
    sza_deg: torch.Tensor,
    vza_deg: torch.Tensor,
    cos_r: torch.Tensor,
    sin_r: torch.Tensor,
    f_iso: float,
    f_vol: float,
    f_geo: float,
    *,
    az_finite: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused pure-PyTorch Roy et al. (2017) c-factor from ``(sza, vza, cos(raa), sin(raa))``."""
    sza = torch.deg2rad(sza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))
    vza = torch.deg2rad(vza_deg.clamp(0.0, MAX_VALID_ZENITH_DEG))

    cos_s = torch.cos(sza)
    sin_s = torch.sin(sza)
    sec_s = 1.0 / cos_s
    tan_s = sin_s * sec_s

    cos_v = torch.cos(vza)
    sin_v = torch.sin(vza)
    sec_v = 1.0 / cos_v
    tan_v = sin_v * sec_v

    # Closed-form nadir (vza = 0, raa = 0) RossThick & LiSparseR kernels.
    sec_s_p1 = sec_s + 1.0
    k_vol_nadir = ((math.pi * 0.5 - sza) * cos_s + sin_s) / (cos_s + 1.0) - (math.pi * 0.25)
    cos_t_nadir = (2.0 * tan_s / sec_s_p1).clamp(max=1.0)
    t_nadir = torch.acos(cos_t_nadir)
    sin_t_nadir = torch.sqrt((1.0 - cos_t_nadir * cos_t_nadir).clamp(min=0.0))
    overlap_nadir = (1.0 / math.pi) * (t_nadir - sin_t_nadir * cos_t_nadir) * sec_s_p1
    k_geo_nadir = overlap_nadir - 0.5 * sec_s_p1
    rho_nadir = f_iso + f_vol * k_vol_nadir + f_geo * k_geo_nadir

    # Observed geometry RossThick & LiSparseR sharing all zenith trig.
    cos_pa = (cos_s * cos_v + sin_s * sin_v * cos_r).clamp(-1.0, 1.0)
    pa = torch.acos(cos_pa)
    sin_pa = torch.sqrt((1.0 - cos_pa * cos_pa).clamp(min=0.0))
    k_vol_obs = ((math.pi * 0.5 - pa) * cos_pa + sin_pa) / (cos_s + cos_v) - (math.pi * 0.25)

    sec_sum = sec_s + sec_v
    tan_sv = tan_s * tan_v
    d_sq = (tan_s * tan_s + tan_v * tan_v - 2.0 * tan_sv * cos_r).clamp(min=0.0)
    cos_t_obs = (2.0 * torch.sqrt(d_sq + (tan_sv * sin_r) ** 2) / sec_sum).clamp(max=1.0)
    t_obs = torch.acos(cos_t_obs)
    sin_t_obs = torch.sqrt((1.0 - cos_t_obs * cos_t_obs).clamp(min=0.0))
    overlap_obs = (1.0 / math.pi) * (t_obs - sin_t_obs * cos_t_obs) * sec_sum
    k_geo_obs = overlap_obs - sec_sum + 0.5 * (1.0 + cos_pa) * (sec_s * sec_v)
    rho_obs = f_iso + f_vol * k_vol_obs + f_geo * k_geo_obs

    geom_ok = (
        torch.isfinite(sza_deg)
        & torch.isfinite(vza_deg)
        & torch.isfinite(cos_r)
        & torch.isfinite(sin_r)
        & (sza_deg >= 0.0)
        & (sza_deg < MAX_VALID_ZENITH_DEG)
        & (vza_deg >= 0.0)
        & (vza_deg < MAX_VALID_ZENITH_DEG)
        & (rho_obs > 0.0)
        & (rho_nadir > 0.0)
    )
    if az_finite is not None:
        geom_ok = geom_ok & az_finite
    safe_obs = torch.where(geom_ok, rho_obs, 1.0)
    return torch.where(geom_ok, rho_nadir / safe_obs, float("nan"))


def brdf_c_factor(
    sza_deg: torch.Tensor,
    saa_deg: torch.Tensor,
    vza_deg: torch.Tensor,
    vaa_deg: torch.Tensor,
    f_iso: float,
    f_vol: float,
    f_geo: float,
) -> torch.Tensor:
    """Compute Roy et al. (2017) c-factor ``rho_model(sza, 0, 0) / rho_model(sza, vza, vaa-saa)``."""
    raa = torch.deg2rad(vaa_deg - saa_deg)
    az_finite = torch.isfinite(saa_deg) & torch.isfinite(vaa_deg)
    return brdf_c_factor_from_trig(
        sza_deg,
        vza_deg,
        torch.cos(raa),
        torch.sin(raa),
        f_iso,
        f_vol,
        f_geo,
        az_finite=az_finite,
    )


def compute_nbar_int16_from_az_vec(
    sr: torch.Tensor,
    sza_deg: torch.Tensor,
    saa_sin: torch.Tensor,
    saa_cos: torch.Tensor,
    vza_deg: torch.Tensor,
    vaa_sin: torch.Tensor,
    vaa_cos: torch.Tensor,
    valid_mask: torch.Tensor,
    f_iso: float,
    f_vol: float,
    f_geo: float,
    out_nodata: int,
    min_valid: int | None,
    max_valid: int | None,
) -> torch.Tensor:
    f_dtype = float_dtype_for_device(sr.device)
    sza_f = sza_deg.to(f_dtype)
    vza_f = vza_deg.to(f_dtype)
    ss_f = saa_sin.to(f_dtype)
    cs_f = saa_cos.to(f_dtype)
    sv_f = vaa_sin.to(f_dtype)
    cv_f = vaa_cos.to(f_dtype)

    az_finite = torch.isfinite(ss_f) & torch.isfinite(cs_f) & torch.isfinite(sv_f) & torch.isfinite(cv_f)
    s_norm = torch.sqrt(ss_f * ss_f + cs_f * cs_f)
    v_norm = torch.sqrt(sv_f * sv_f + cv_f * cv_f)
    s_ok = s_norm > 0.0
    v_ok = v_norm > 0.0
    s_inv = 1.0 / torch.where(s_ok, s_norm, 1.0)
    v_inv = 1.0 / torch.where(v_ok, v_norm, 1.0)

    cs_u = torch.where(s_ok, cs_f * s_inv, 1.0)
    ss_u = torch.where(s_ok, ss_f * s_inv, 0.0)
    cv_u = torch.where(v_ok, cv_f * v_inv, 1.0)
    sv_u = torch.where(v_ok, sv_f * v_inv, 0.0)

    cos_r = (cv_u * cs_u + sv_u * ss_u).clamp(-1.0, 1.0)
    sin_r = (sv_u * cs_u - cv_u * ss_u).clamp(-1.0, 1.0)

    c_fac = brdf_c_factor_from_trig(
        sza_f,
        vza_f,
        cos_r,
        sin_r,
        f_iso,
        f_vol,
        f_geo,
        az_finite=az_finite,
    )
    nbar_f = c_fac * sr.to(f_dtype)
    ok = valid_mask & torch.isfinite(nbar_f)
    rounded = torch.round(torch.where(ok, nbar_f, 0.0)).clamp(-32767.0, 32767.0)
    if min_valid is not None:
        ok = ok & (rounded >= float(min_valid))
    if max_valid is not None:
        ok = ok & (rounded <= float(max_valid))

    nd = torch.tensor(out_nodata, dtype=torch.int16, device=sr.device)
    return torch.where(ok, rounded.to(torch.int16), nd)


def compute_nbar_int16(
    sr: torch.Tensor,
    sza_deg: torch.Tensor,
    saa_deg: torch.Tensor,
    vza_deg: torch.Tensor,
    vaa_deg: torch.Tensor,
    valid_mask: torch.Tensor,
    f_iso: float,
    f_vol: float,
    f_geo: float,
    out_nodata: int,
    min_valid: int | None,
    max_valid: int | None,
) -> torch.Tensor:
    f_dtype = float_dtype_for_device(sr.device)
    c_fac = brdf_c_factor(
        sza_deg.to(f_dtype),
        saa_deg.to(f_dtype),
        vza_deg.to(f_dtype),
        vaa_deg.to(f_dtype),
        f_iso,
        f_vol,
        f_geo,
    )
    nbar_f = c_fac * sr.to(f_dtype)
    ok = valid_mask & torch.isfinite(nbar_f)
    rounded = torch.round(torch.where(ok, nbar_f, 0.0)).clamp(-32767.0, 32767.0)
    if min_valid is not None:
        ok = ok & (rounded >= float(min_valid))
    if max_valid is not None:
        ok = ok & (rounded <= float(max_valid))

    nd = torch.tensor(out_nodata, dtype=torch.int16, device=sr.device)
    return torch.where(ok, rounded.to(torch.int16), nd)


def get_brdf_runner(
    bkey: str,
    *,
    device: torch.device,
    out_nodata: int,
    min_valid: int | None,
    max_valid: int | None,
    compile_mode: str | None,
) -> Callable[..., torch.Tensor]:
    f_iso, f_vol, f_geo = S2_BRDF_PARAMS[bkey]
    if not compile_mode:
        return lambda sr_x, sza_x, ss_x, cs_x, vza_x, sv_x, cv_x, vm_x: compute_nbar_int16_from_az_vec(
            sr_x, sza_x, ss_x, cs_x, vza_x, sv_x, cv_x, vm_x, f_iso, f_vol, f_geo, out_nodata, min_valid, max_valid
        )
    key = (bkey, device.type, compile_mode, out_nodata, min_valid, max_valid)
    runner = COMPILED_BRDF_CACHE.get(key)
    if runner is None:
        def kernel(
            sr_x: torch.Tensor,
            sza_x: torch.Tensor,
            ss_x: torch.Tensor,
            cs_x: torch.Tensor,
            vza_x: torch.Tensor,
            sv_x: torch.Tensor,
            cv_x: torch.Tensor,
            vm_x: torch.Tensor,
        ) -> torch.Tensor:
            return compute_nbar_int16_from_az_vec(
                sr_x, sza_x, ss_x, cs_x, vza_x, sv_x, cv_x, vm_x, f_iso, f_vol, f_geo, out_nodata, min_valid, max_valid
            )

        runner = maybe_compile(kernel, compile_mode=compile_mode, device=device)
        COMPILED_BRDF_CACHE[key] = runner
    return runner


def apply_s2_brdf_from_5km(
    sr: torch.Tensor | np.ndarray,
    band: str,
    angle_grids: S2AngleGrids5km,
    *,
    cloud_mask: torch.Tensor | np.ndarray | None = None,
    in_nodata: int = const.Int16_NoData,
    out_nodata: int = const.Int16_NoData,
    min_valid: int | None = None,
    max_valid: int | None = None,
    tile_chunk_rows: int = 1024,
    device: str | torch.device | None = None,
    compile_mode: str | None = None,
    return_cpu: bool = False,
    precomputed_solar: PrecomputedSolar5km | None = None,
) -> torch.Tensor:
    """Row-chunked 5 km -> target-resolution angle upsampling + RTLSR BRDF + cloud masking."""
    bkey = normalize_s2_band_key(band)
    if bkey not in angle_grids.vza or bkey not in angle_grids.vaa:
        raise KeyError(f"Viewing angle grids missing band {bkey!r} (available: {sorted(angle_grids.vza)})")

    sr_src = as_device_tensor(sr)
    if sr_src.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) SR raster, got shape {tuple(sr_src.shape)}")
    h, w = sr_src.shape
    dev = sr_src.device if device is None else resolve_device(device)
    out_dev = torch.device("cpu") if return_cpu else dev

    if h == 0 or w == 0:
        return torch.empty((h, w), dtype=torch.int16, device=out_dev)

    cld_src = None
    if cloud_mask is not None:
        cld_src = as_device_tensor(cloud_mask)
        if cld_src.shape != (h, w):
            raise ValueError(f"cloud_mask shape {tuple(cld_src.shape)} != SR shape {(h, w)}")

    # Pre-fill the 23x23 angle grids once outside the row-chunk loop.
    solar = precomputed_solar if precomputed_solar is not None else prepare_solar_5km(angle_grids)
    sza_filled = solar.sza_filled
    saa_sin_f = solar.saa_sin_filled
    saa_cos_f = solar.saa_cos_filled

    vza_filled = fill_angle_grid_5km(angle_grids.vza[bkey])
    vaa_rad = np.deg2rad(angle_grids.vaa[bkey])
    vaa_sin_f = fill_angle_grid_5km(np.sin(vaa_rad))
    vaa_cos_f = fill_angle_grid_5km(np.cos(vaa_rad))

    f_dtype = float_dtype_for_device(dev)
    runner = get_brdf_runner(
        bkey,
        device=dev,
        out_nodata=out_nodata,
        min_valid=min_valid,
        max_valid=max_valid,
        compile_mode=compile_mode,
    )

    out = torch.empty((h, w), dtype=torch.int16, device=out_dev)
    chunk = h if (tile_chunk_rows <= 0 or tile_chunk_rows >= h) else int(tile_chunk_rows)

    for y0 in range(0, h, chunk):
        y1 = min(y0 + chunk, h)
        sr_c = as_device_tensor(sr_src[y0:y1, :], device=dev)
        if sr_c.dtype == torch.uint16:
            sr_c = sr_c.to(torch.int32)
        vm_c = sr_c != in_nodata
        if sr_c.is_floating_point():
            vm_c = vm_c & torch.isfinite(sr_c)
        if cld_src is not None:
            cld_c = as_device_tensor(cld_src[y0:y1, :], device=dev)
            if cld_c.dtype == torch.uint16:
                cld_c = cld_c.to(torch.int32)
            vm_c = vm_c & (cld_c == 0)

        sza_c = sample_angle_grid_5km(sza_filled, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)
        saa_sin_c = sample_angle_grid_5km(saa_sin_f, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)
        saa_cos_c = sample_angle_grid_5km(saa_cos_f, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)
        vza_c = sample_angle_grid_5km(vza_filled, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)
        vaa_sin_c = sample_angle_grid_5km(vaa_sin_f, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)
        vaa_cos_c = sample_angle_grid_5km(vaa_cos_f, h, w, y0=y0, y1=y1, device=dev, dtype=f_dtype)

        nbar_c = runner(sr_c, sza_c, saa_sin_c, saa_cos_c, vza_c, vaa_sin_c, vaa_cos_c, vm_c)
        out[y0:y1, :] = nbar_c.to(out_dev)

    return out
