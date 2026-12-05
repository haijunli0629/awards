"""
First-principles downstream pipeline & independent scientific oracle tests.

Unlike unit tests paired to internal helpers, these tests verify legitimate
end-to-end downstream behavior:
  1. Independent published-equation oracles (zero `awards` math code reused):
     - Lucht et al. (2000) RTLSR + Roy et al. (2017a,b) BRDF c-factor across all
       10 Sentinel-2 bands + physical invariants (nadir c=1, azimuth-rotation
       invariance across 0/360 deg, hotspot backscatter direction).
     - All 12 published vegetation index equations on real `gdal_calc.py` outputs.
     - All 54 spectral-temporal & VI-ranked phenological metrics + monotonicity
       & amplitude invariants.
  2. Full HLS downstream CLI chain (raw L30+S30 granules -> Stage 03 -> 04 -> 05
     -> 06 -> 07 -> 08 -> COG/STAC) invoking the actual `script/hls/*.py`
     entrypoints with zero hand-crafted intermediate files.
  3. Full Sentinel-2 -> Crop ML downstream CLI chain (raw Baseline N0400 `.SAFE`
     JP2s & MTD_TL.xml -> Stage 03 (real Fmask+SCL+N0400) -> 04 -> 05 -> 06 ->
     07_1/07_2 -> 08 -> 09 -> 10 -> 11 -> 12 -> Crop ML Steps 01 -> 02 -> 03 ->
     04 -> 4.2) invoking the actual `script/s2/*.py` and
     `script/crop_classification/*.py` entrypoints and verifying downstream crop
     classification accuracy + NoData preservation.

Requires real GDAL (`osgeo.gdal` + `gdal_calc.py`), JP2OpenJPEG, RIOS,
`fmask_l2a`, `rasterio`, and `mpirun`. Automatically skipped when GDAL is absent.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

gdal = pytest.importorskip("osgeo.gdal")
ogr = pytest.importorskip("osgeo.ogr")
osr = pytest.importorskip("osgeo.osr")

gdal.UseExceptions()
ogr.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[1]
MPIRUN = shutil.which("mpirun")


# ===========================================================================
# INDEPENDENT FIRST-PRINCIPLES SCIENTIFIC ORACLES (ZERO `awards` IMPORTS!)
# ===========================================================================

# Roy et al. (2017a, RSE 193:244-255; 2017b, RSE 199:1-16) MODIS RTLSR params
_ROY2017_PARAMS = {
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


def _oracle_rtlsr_rho(sza_deg: float, vza_deg: float, raa_deg: float, band: str) -> float:
    """
    Independent implementation of Lucht, Schaaf & Strahler (2000), IEEE TGRS
    38(2):977-998, Equations 38-42 (RossThick + LiSparseR with h/b=2, b/r=1).
    """
    f_iso, f_vol, f_geo = _ROY2017_PARAMS[band]
    ti = math.radians(sza_deg)
    tv = math.radians(vza_deg)
    phi = math.radians(raa_deg)

    # Phase angle xi (Eq. 43)
    cos_xi = math.cos(ti) * math.cos(tv) + math.sin(ti) * math.sin(tv) * math.cos(phi)
    cos_xi = max(-1.0, min(1.0, cos_xi))
    xi = math.acos(cos_xi)

    # RossThick volumetric kernel (Eq. 38)
    k_vol = ((math.pi / 2.0 - xi) * cos_xi + math.sin(xi)) / (math.cos(ti) + math.cos(tv)) - math.pi / 4.0

    # LiSparseR geometric-optical kernel (Eq. 39-42, b/r = 1 => ti'=ti, tv'=tv; h/b = 2)
    sec_ti = 1.0 / math.cos(ti)
    sec_tv = 1.0 / math.cos(tv)
    D = math.sqrt(math.tan(ti) ** 2 + math.tan(tv) ** 2 - 2.0 * math.tan(ti) * math.tan(tv) * math.cos(phi))
    cos_t = 2.0 * math.sqrt(D * D + (math.tan(ti) * math.tan(tv) * math.sin(phi)) ** 2) / (sec_ti + sec_tv)
    cos_t = max(-1.0, min(1.0, cos_t))
    t = math.acos(cos_t)
    overlap = (1.0 / math.pi) * (t - math.sin(t) * cos_t) * (sec_ti + sec_tv)
    k_geo = overlap - sec_ti - sec_tv + 0.5 * (1.0 + cos_xi) * sec_ti * sec_tv

    return f_iso + f_vol * k_vol + f_geo * k_geo


def _oracle_brdf_nbar(sr_dn: float, sza_deg: float, saa_deg: float, vza_deg: float, vaa_deg: float, band: str) -> int:
    raa = abs((saa_deg - vaa_deg) % 360.0)
    if raa > 180.0:
        raa = 360.0 - raa
    c_factor = _oracle_rtlsr_rho(sza_deg, 0.0, 0.0, band) / _oracle_rtlsr_rho(sza_deg, vza_deg, raa, band)
    return int(round(c_factor * sr_dn))


def _oracle_all_12_vis(b: dict[str, float]) -> dict[str, int | None]:
    """
    Independent published formulas for all 12 VIs from scaled reflectance DN (0..10000).
    Returns scaled Int16 integer value or None when undefined / out of valid domain.
    """
    def _ratio(num: float, den: float, lo: float = -1.0, hi: float = 1.0, scale: float = 10000.0):
        if den == 0:
            return None
        v = num / den
        if not math.isfinite(v) or v < lo or v > hi:
            return None
        return int(round(v * scale))

    B, G, R = b["blue"], b["green"], b["red"]
    RE1, RE2, RE3 = b["re1"], b["re2"], b["re3"]
    NIR, SW1, SW2 = b["nir"], b["swir1"], b["swir2"]

    evi_den = (NIR * 1e-4) + 6.0 * (R * 1e-4) - 7.5 * (B * 1e-4) + 1.0
    savi_den = (NIR + R) * 1e-4 + 0.5
    nirv_val = None if (NIR + R) == 0 else ((NIR - R) / (NIR + R)) * (NIR * 1e-4)
    if nirv_val is not None and (-1.0 <= nirv_val <= 1.0):
        nirv_val = int(round(nirv_val * 10000.0))
    else:
        nirv_val = None
    ireci_val = None if (RE1 == 0 or RE2 == 0) else ((RE3 - R) * 1e-4 * RE2) / RE1
    if ireci_val is not None and (-3.0 <= ireci_val <= 3.0):
        ireci_val = int(round(ireci_val * 10000.0))
    else:
        ireci_val = None
    rep_val = None if (RE2 - RE1) == 0 else 705.0 + 35.0 * (((RE3 + R) / 2.0 - RE1) / (RE2 - RE1))
    if rep_val is not None and (0.0 <= rep_val <= 10000.0):
        rep_val = int(round(rep_val))
    else:
        rep_val = None

    return {
        "NDVI": _ratio(NIR - R, NIR + R),
        "NDWI": _ratio(NIR - SW1, NIR + SW1),
        "SWSW": _ratio(SW1 - SW2, SW1 + SW2),
        "NDTI": _ratio(SW1 - SW2, SW1 + SW2),
        "NBR":  _ratio(NIR - SW2, NIR + SW2),
        "NDBI": _ratio(SW1 - NIR, SW1 + NIR),
        "NDSI": _ratio(G - SW1, G + SW1),
        "EVI":  _ratio(2.5 * (NIR - R) * 1e-4, evi_den),
        "SAVI": _ratio(1.5 * (NIR - R) * 1e-4, savi_den),
        "NIRv": nirv_val,
        "IRECI": ireci_val,
        "REP":  rep_val,
    }


def _oracle_27_metrics_1d(vals: np.ndarray, rank_vals: np.ndarray | None = None, nodata: int = -32768) -> dict[str, int]:
    """
    Independent pure-NumPy implementation of AWARDS's 27 spectral-temporal
    (or VI-ranked) phenological metrics for a single pixel time series.
    """
    stat_names = [
        "smin", "p10", "p25", "p50", "p75", "p90", "smax",
        "av90smax", "std90smax", "av75smax", "std75smax", "av50smax", "std50smax",
        "av2575", "std2575", "avsmin50", "stdsmin50", "avsmin25", "stdsmin25",
        "avsmin10", "stdsmin10",
        "ampsmaxsmin", "amp7525", "ampsmax75", "ampsmax50", "amp50smin", "amp25smin",
    ]
    if rank_vals is None:
        valid = vals[np.isfinite(vals)]
        n = len(valid)
        if n == 0:
            return {k: nodata for k in stat_names}
        sv = np.sort(valid)
        # Nearest-rank percentile indices matching numpy percentile(..., method="nearest")
        def _p_idx(q: float) -> int:
            return int(np.rint((q / 100.0) * (n - 1)))

        idx_smin = 1 if n >= 2 else None
        idx_smax = n - 2 if n >= 2 else None
        idx_p10, idx_p25, idx_p50, idx_p75, idx_p90 = (_p_idx(q) for q in (10, 25, 50, 75, 90))
        anchors = {
            "smin": sv[idx_smin] if idx_smin is not None else np.nan,
            "p10": sv[idx_p10], "p25": sv[idx_p25],
            "p50": sv[idx_p50], "p75": sv[idx_p75], "p90": sv[idx_p90],
            "smax": sv[idx_smax] if idx_smax is not None else np.nan,
        }
        out = {k: (nodata if not np.isfinite(v) else int(np.rint(v))) for k, v in anchors.items()}

        def _range_stats(lo_v: float, hi_v: float):
            if not (np.isfinite(lo_v) and np.isfinite(hi_v)):
                return nodata, nodata
            if lo_v > hi_v:
                lo_v, hi_v = hi_v, lo_v
            sub = valid[(valid >= lo_v) & (valid <= hi_v)]
            if len(sub) == 0:
                return nodata, nodata
            av = int(np.rint(np.mean(sub)))
            sd = 0 if len(sub) == 1 else int(np.rint(np.std(sub, ddof=1)))
            return av, sd

        intervals = [
            ("90smax", anchors["p90"], anchors["smax"]),
            ("75smax", anchors["p75"], anchors["smax"]),
            ("50smax", anchors["p50"], anchors["smax"]),
            ("2575", anchors["p25"], anchors["p75"]),
            ("smin50", anchors["smin"], anchors["p50"]),
            ("smin25", anchors["smin"], anchors["p25"]),
            ("smin10", anchors["smin"], anchors["p10"]),
        ]
        for tag, lo_v, hi_v in intervals:
            out[f"av{tag}"], out[f"std{tag}"] = _range_stats(lo_v, hi_v)
    else:
        # Sort columns by rank_vals ascending (valid rank_vals only, NaNs pushed to end)
        valid_mask = np.isfinite(rank_vals)
        n = int(np.sum(valid_mask))
        if n == 0 or not np.any(np.isfinite(vals)):
            return {k: nodata for k in stat_names}
        order = np.argsort(np.where(valid_mask, rank_vals, np.inf), kind="mergesort")
        ordered_band = vals[order[:n]]

        def _p_idx(q: float) -> int:
            return int(np.rint((q / 100.0) * (n - 1)))

        i_smin = 1 if n >= 2 else None
        i_smax = n - 2 if n >= 2 else None
        i_p10, i_p25, i_p50, i_p75, i_p90 = (_p_idx(q) for q in (10, 25, 50, 75, 90))
        idx_map = {"smin": i_smin, "p10": i_p10, "p25": i_p25, "p50": i_p50, "p75": i_p75, "p90": i_p90, "smax": i_smax}
        anchors = {k: (ordered_band[idx] if idx is not None else np.nan) for k, idx in idx_map.items()}
        out = {k: (nodata if not np.isfinite(v) else int(np.rint(v))) for k, v in anchors.items()}

        def _span_stats(lo_i: int | None, hi_i: int | None):
            if lo_i is None or hi_i is None:
                return nodata, nodata
            if lo_i > hi_i:
                lo_i, hi_i = hi_i, lo_i
            sub = ordered_band[lo_i:hi_i + 1]
            sub = sub[np.isfinite(sub)]
            if len(sub) == 0:
                return nodata, nodata
            av = int(np.rint(np.mean(sub)))
            sd = 0 if len(sub) == 1 else int(np.rint(np.std(sub, ddof=1)))
            return av, sd

        spans = [
            ("90smax", i_p90, i_smax), ("75smax", i_p75, i_smax), ("50smax", i_p50, i_smax),
            ("2575", i_p25, i_p75), ("smin50", i_smin, i_p50), ("smin25", i_smin, i_p25),
            ("smin10", i_smin, i_p10),
        ]
        for tag, lo_i, hi_i in spans:
            out[f"av{tag}"], out[f"std{tag}"] = _span_stats(lo_i, hi_i)

    def _amp(a_key: str, b_key: str) -> int:
        va, vb = out[a_key], out[b_key]
        if va == nodata or vb == nodata:
            return nodata
        return va - vb

    out["ampsmaxsmin"] = _amp("smax", "smin")
    out["amp7525"] = _amp("p75", "p25")
    out["ampsmax75"] = _amp("smax", "p75")
    out["ampsmax50"] = _amp("smax", "p50")
    out["amp50smin"] = _amp("p50", "smin")
    out["amp25smin"] = _amp("p25", "smin")
    return out


# ===========================================================================
# Helpers for GeoTIFF / JP2 / Shapefile / CLI execution
# ===========================================================================

def _wkt(epsg: int) -> str:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def _write_raster(
    path: Path,
    arr: np.ndarray,
    *,
    gdal_dtype: int,
    nodata: int | float | None,
    geos: tuple[float, float, float, float, float, float],
    epsg: int,
    driver_name: str = "GTiff",
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = arr.shape
    if driver_name == "JP2OpenJPEG":
        mem = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal_dtype)
        mem.SetGeoTransform(geos)
        mem.SetProjection(_wkt(epsg))
        b = mem.GetRasterBand(1)
        b.WriteArray(arr)
        if nodata is not None:
            b.SetNoDataValue(nodata)
        jp2_drv = gdal.GetDriverByName("JP2OpenJPEG")
        out_ds = jp2_drv.CreateCopy(str(path), mem, options=["REVERSIBLE=YES", "QUALITY=100"])
        out_ds.FlushCache()
        out_ds = None
        mem = None
    else:
        drv = gdal.GetDriverByName("GTiff")
        ds = drv.Create(str(path), cols, rows, 1, gdal_dtype, options=["COMPRESS=LZW", "TILED=YES"])
        ds.SetGeoTransform(geos)
        ds.SetProjection(_wkt(epsg))
        b = ds.GetRasterBand(1)
        b.WriteArray(arr)
        if nodata is not None:
            b.SetNoDataValue(nodata)
        ds.FlushCache()
        ds = None
    return str(path)


def _read_tif(path: str | Path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    assert ds is not None, f"Failed to open {path}"
    b = ds.GetRasterBand(1)
    arr = b.ReadAsArray()
    nd = b.GetNoDataValue()
    dt = b.DataType
    ds = None
    return arr, nd, dt


def _write_poly_shp(path: Path, minx: float, miny: float, maxx: float, maxy: float) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if path.exists():
        drv.DeleteDataSource(str(path))
    ds = drv.CreateDataSource(str(path))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    lyr = ds.CreateLayer("tile", srs, ogr.wkbPolygon)
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)]:
        ring.AddPoint(x, y)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetGeometry(poly)
    lyr.CreateFeature(feat)
    feat = ds = None
    return str(path)


def _run_cli(cmd: list[str], *, mpi_ranks: int = 0) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    # Prevent OpenMPI inside Slurm job steps from colliding with outer Slurm env vars
    for k in (
        "SLURM_JOBID", "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_NTASKS",
        "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_TASKS_PER_NODE", "SLURM_NODELIST",
    ):
        env.pop(k, None)
    env["OMPI_MCA_shmem_mmap_enable_nfs_warning"] = "0"
    full_cmd = ([MPIRUN, "-n", str(mpi_ranks)] + cmd) if (mpi_ranks > 0 and MPIRUN) else cmd
    res = subprocess.run(full_cmd, cwd=str(REPO_ROOT), env=env, text=True, capture_output=True)
    assert res.returncode == 0, (
        f"CLI failed (rc={res.returncode}): {' '.join(full_cmd)}\n"
        f"--- STDOUT ---\n{res.stdout[-3000:]}\n--- STDERR ---\n{res.stderr[-3000:]}"
    )
    return res


# ===========================================================================
# 1. INDEPENDENT FIRST-PRINCIPLES SCIENTIFIC ORACLES & PHYSICAL INVARIANTS
# ===========================================================================

def test_first_principles_scientific_oracles_and_invariants(tmp_path):
    from awards.common import const
    from awards.common.img import S2BandImgSpace
    from awards.metrics.hls import metrics_all as hls_metrics_all
    from awards.s2.brdf import brdf_correct, c_factor
    from awards.vi import vi_common

    # --- A. Independent Lucht (2000) / Roy (2017) BRDF oracle across ALL 10 bands + physical invariants ---
    for band in _ROY2017_PARAMS:
        param = c_factor.BRDF_PARAMS[band]
        # 1) Nadir viewing invariant: vza = 0 => c-factor MUST be identically 1.0 => NBAR == SR
        out_nadir = brdf_correct.core_calculation(
            param,
            np.array([0.25], dtype=np.float64),
            np.array([35.0], dtype=np.float64),
            np.array([150.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([42.0], dtype=np.float64),
            np.array([1], dtype=np.uint8),
        )
        assert int(out_nadir[0]) == 2500, f"{band}: nadir NBAR != SR ({out_nadir[0]})"

        # 2) Azimuth-rotation invariance across 0/360 wrap seam + exact match to independent Lucht (2000) oracle
        sza, vza, sr_val = 32.5, 9.4, 3456.0
        saa_cases = [(140.0, 100.0), (20.0, 340.0), (355.0, 315.0)]  # all have RAA = 40 deg!
        expected = _oracle_brdf_nbar(sr_val, sza, 140.0, vza, 100.0, band)
        results = []
        for saa, vaa in saa_cases:
            res = brdf_correct.core_calculation(
                param,
                np.array([sr_val / 10000.0], dtype=np.float64),
                np.array([sza], dtype=np.float64),
                np.array([saa], dtype=np.float64),
                np.array([vza], dtype=np.float64),
                np.array([vaa], dtype=np.float64),
                np.array([1], dtype=np.uint8),
            )
            results.append(int(res[0]))
            assert abs(int(res[0]) - expected) <= 1, f"{band} ({saa},{vaa}): got {res[0]}, oracle {expected}"
        assert len(set(results)) == 1, f"{band}: azimuth-rotation invariance broken: {results}"

        # 3) Hotspot backscatter physical direction: vza=sza, raa=0 => minimal shadow => c < 1 => NBAR < SR
        out_hs = brdf_correct.core_calculation(
            param,
            np.array([0.30], dtype=np.float64),
            np.array([30.0], dtype=np.float64),
            np.array([150.0], dtype=np.float64),
            np.array([30.0], dtype=np.float64),
            np.array([150.0], dtype=np.float64),
            np.array([1], dtype=np.uint8),
        )
        assert int(out_hs[0]) < 3000, f"{band}: hotspot NBAR should be < SR (got {out_hs[0]})"

    # --- B. Independent oracle for ALL 12 vegetation indices on real gdal_calc.py GeoTIFFs ---
    # 6 diverse land-cover + edge-case pixels:
    #   0: Healthy veg, 1: Bright soil (Red=6000 EVI int16 trap), 2: Water (G>SW1, NIR<R),
    #   3: Snow (G>>SW1 -> high NDSI), 4: 256x256 int16 overflow + NDVI==0, 5: NoData (-9999)
    pixels = [
        dict(blue=500,  green=900,  red=700,  re1=1200, re2=3200, re3=4600, nir=5200, swir1=2100, swir2=1100),
        dict(blue=3000, green=4200, red=6000, re1=5200, re2=5800, re3=6400, nir=7000, swir1=4800, swir2=3600),
        dict(blue=1200, green=1400, red=800,  re1=600,  re2=500,  re3=450,  nir=300,  swir1=200,  swir2=150),
        dict(blue=8000, green=8500, red=8200, re1=7800, re2=7600, re3=7500, nir=7000, swir1=1200, swir2=900),
        dict(blue=512,  green=512,  red=256,  re1=256,  re2=256,  re3=512,  nir=256,  swir1=512,  swir2=256),
        dict(blue=-9999, green=-9999, red=-9999, re1=-9999, re2=-9999, re3=-9999, nir=-9999, swir1=-9999, swir2=-9999),
    ]
    geos_u = (500000.0, 10.0, 0.0, 4500000.0, 0.0, -10.0)
    bpaths = {}
    for bname in ("blue", "green", "red", "re1", "re2", "re3", "nir", "swir1", "swir2"):
        vals = np.array([[p[bname] for p in pixels]], dtype=np.int16)
        bpaths[bname] = _write_raster(tmp_path / f"{bname}.tif", vals, gdal_dtype=gdal.GDT_Int16,
                                      nodata=-9999, geos=geos_u, epsg=32614)
    space = S2BandImgSpace(
        blue=bpaths["blue"], green=bpaths["green"], red=bpaths["red"],
        re1=bpaths["re1"], re2=bpaths["re2"], re3=bpaths["re3"],
        nir=bpaths["nir"], nnir=bpaths["nir"], swir1=bpaths["swir1"], swir2=bpaths["swir2"],
    )
    vi_dir = tmp_path / "vi_oracle"
    vi_dir.mkdir()
    assert vi_common.cal_vi(space, const.ALL_VI_BAND_LIST, str(vi_dir), "O.", with_overwrite=True)

    for vi_name in const.ALL_VI_BAND_LIST:
        arr, nd, dt = _read_tif(vi_dir / f"O.{vi_name}.tif")
        assert dt == gdal.GDT_Int16 and nd == const.Int16_NoData
        assert arr[0, 5] == const.Int16_NoData, f"{vi_name}: NoData px 5 not masked"
        for px_i in range(5):
            expected_val = _oracle_all_12_vis(pixels[px_i])[vi_name]
            got_val = int(arr[0, px_i])
            if expected_val is None:
                assert got_val == const.Int16_NoData, f"{vi_name} px {px_i}: expected NoData, got {got_val}"
            else:
                assert abs(got_val - expected_val) <= 1, (
                    f"{vi_name} px {px_i}: got {got_val}, independent oracle expected {expected_val}"
                )

    # --- C. Independent oracle for ALL 54 temporal metrics (27 self + 27 VI-ranked) ---
    rng = np.random.default_rng(123)
    T, H, W = 9, 5, 6
    geos_deg = (-100.0, 0.001, 0.0, 41.0, 0.0, -0.001)
    vi_cube = rng.integers(-1500, 8500, size=(T, H, W), dtype=np.int16)
    sr_cube = rng.integers(300, 6000, size=(T, H, W), dtype=np.int16)
    # Plant tricky cases: (0,0) has 0 VI & missing dates; (0,1) has 1 valid VI; (0,2) all-tied VI; (0,3) all-NoData VI; (0,4) 1 valid SR
    vi_cube[0, 0, 0] = 0
    vi_cube[1, 0, 0] = const.Int16_NoData
    sr_cube[1, 0, 0] = -9999
    vi_cube[:, 0, 1] = const.Int16_NoData
    vi_cube[4, 0, 1] = 2500
    vi_cube[:, 0, 2] = 4000
    vi_cube[:, 0, 3] = const.Int16_NoData
    sr_cube[:, 0, 4] = -9999
    sr_cube[3, 0, 4] = 4123

    m_in = tmp_path / "m_in" / "2022" / "N40W100" / "CF_1_Week"
    for t in range(T):
        _write_raster(m_in / f"HLS.C30.N40W100.CF_1_Week.2022.{t + 1:02d}.NDVI.tif",
                      vi_cube[t], gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData, geos=geos_deg, epsg=4326)
        _write_raster(m_in / f"HLS.C30.N40W100.CF_1_Week.2022.{t + 1:02d}.Red.tif",
                      sr_cube[t], gdal_dtype=gdal.GDT_Int16, nodata=-9999, geos=geos_deg, epsg=4326)

    m_out = tmp_path / "m_out"
    hls_metrics_all.do(
        indir=str(tmp_path / "m_in"), deg_tile="N40W100", band_list=["Red"], vi_band="NDVI",
        nodata=-9999, frequency="1w", outdir=str(m_out),
        start_year_nth="2022.01", end_year_nth="2022.09",
        batch_size_in_height=3, batch_size_in_width=4, with_overwrite=True,
    )
    met_dir = m_out / "2022.01-2022.09" / "N40W100" / "CF_1_Week"

    # Load ALL 27 self-ranked Red + ALL 27 VI-ranked Red.NDVI GeoTIFFs = 54 files!
    stat_keys = list(_oracle_27_metrics_1d(np.array([1.0, 2.0, 3.0])).keys())
    assert len(stat_keys) == 27
    self_maps = {}
    vi_maps = {}
    for sk in stat_keys:
        self_maps[sk], nd_s, dt_s = _read_tif(met_dir / f"HLS.C30.N40W100.CF_1_Week.2022.01-2022.09.Red.{sk}.tif")
        vi_maps[sk], nd_v, dt_v = _read_tif(met_dir / f"HLS.C30.N40W100.CF_1_Week.2022.01-2022.09.Red.{sk}.NDVI.tif")
        assert dt_s == gdal.GDT_Int16 and nd_s == const.Int16_NoData
        assert dt_v == gdal.GDT_Int16 and nd_v == const.Int16_NoData

    for r in range(H):
        for c in range(W):
            sr_f = np.where(sr_cube[:, r, c] == -9999, np.nan, sr_cube[:, r, c].astype(np.float64))
            vi_f = np.where(vi_cube[:, r, c] == const.Int16_NoData, np.nan, vi_cube[:, r, c].astype(np.float64))
            exp_self = _oracle_27_metrics_1d(sr_f, rank_vals=None)
            exp_vi = _oracle_27_metrics_1d(sr_f, rank_vals=vi_f)
            for sk in stat_keys:
                got_s = int(self_maps[sk][r, c])
                got_v = int(vi_maps[sk][r, c])
                assert abs(got_s - exp_self[sk]) <= 1, f"Self Red.{sk} ({r},{c}): got {got_s}, oracle {exp_self[sk]}"
                assert abs(got_v - exp_vi[sk]) <= 1, f"VI-rank Red.{sk}.NDVI ({r},{c}): got {got_v}, oracle {exp_vi[sk]}"
            # Monotonicity & non-negativity invariants on self-ranked stats
            if self_maps["p50"][r, c] != const.Int16_NoData:
                assert (
                    self_maps["p10"][r, c] <= self_maps["p25"][r, c] <= self_maps["p50"][r, c]
                    <= self_maps["p75"][r, c] <= self_maps["p90"][r, c]
                )
                for sd_k in ("std90smax", "std75smax", "std50smax", "std2575", "stdsmin50", "stdsmin25", "stdsmin10"):
                    if self_maps[sd_k][r, c] != const.Int16_NoData:
                        assert self_maps[sd_k][r, c] >= 0


# ===========================================================================
# 2. FULL HLS DOWNSTREAM CLI CHAIN (RAW L30+S30 -> STAGES 03..08 -> COG/STAC)
# ===========================================================================

def test_full_hls_downstream_cli_chain(tmp_path):
    """
    Starts ONLY from raw synthetic L30 + S30 granules on 2 overlapping UTM tiles
    across 2 years (2021.52 -> 2022.05, missing 2022.03) and runs the actual
    canonical CLI scripts Stage 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> COG/STAC
    with zero hand-crafted intermediate files.
    """
    from awards.common import const
    from awards.util.rs_file_util import HlsDirUtil

    raw_dir = tmp_path / "hls_raw"
    s03_dir = tmp_path / "hls_s03"
    s04_dir = tmp_path / "hls_s04_med"
    s05_dir = tmp_path / "hls_s05_deg"
    s06_dir = tmp_path / "hls_s06_fill"
    s08_dir = tmp_path / "hls_s08_met"
    shp_dir = tmp_path / "shp"

    # Tiny WGS84 tile bbox: [-100.006, 40.000] to [-100.000, 40.006] at 0.001 deg -> 6x6 pixels
    _write_poly_shp(shp_dir / "N40W100.shp", -100.006, 40.000, -100.000, 40.006)
    csv_path = tmp_path / "deg_join.csv"
    csv_path.write_text("utm_tile,deg_tile\n14TML,N40W100\n14TNL,N40W100\n")

    # UTM 14N grid covering [-100.01..-99.99, 39.99..40.01]
    geos_u = (413500.0, 50.0, 0.0, 4429500.0, 0.0, -50.0)
    U_H, U_W = 40, 40

    # Raw sensor band sets matching HlsDir.determine_bands (L30 & S30)
    l30_bands = const.HLS_L30_ALL_BANDS
    s30_bands = const.HLS_S30_ALL_BANDS

    def _write_raw_granule(sensor: str, tile: str, year: int, doy: int, vals: dict[str, int], fmask_val: int):
        subpath = HlsDirUtil.build_path(sensor, year, tile)
        gran = f"HLS.{sensor}.T{tile}.{year}{doy:03d}T170000.v2.0"
        gdir = raw_dir / subpath / gran
        _write_raster(gdir / f"{gran}.Fmask.tif", np.full((U_H, U_W), fmask_val, dtype=np.uint8),
                      gdal_dtype=gdal.GDT_Byte, nodata=255, geos=geos_u, epsg=32614)
        b_list = l30_bands if sensor == "L30" else s30_bands
        for b in b_list:
            v = vals.get(b, 1000)
            _write_raster(gdir / f"{gran}.{b}.tif", np.full((U_H, U_W), v, dtype=np.int16),
                          gdal_dtype=gdal.GDT_Int16, nodata=-9999, geos=geos_u, epsg=32614)

    # Plant a realistic seasonal trajectory across 2 years (2021.52 -> 2022.05, week 2022.03 missing!):
    #   - 2021.52 (DOY 360): L30 on 14TML (Clear, Red=1000, Nnir=2000, Tir1=-500 sub-freezing!)
    #                        + S30 on 14TNL (HA smoke fmask=192, Red=8500 -> overlap MUST pick Clear 14TML!)
    #   - 2022.01 (DOY 1, 3, 5): tests January MetaDoy (doy < n_granules!) + HA upgrade at 2022.01 (all HA=192, Red=9000)
    #   - 2022.02 (DOY 10): Cloud-masked everywhere (fmask=2) -> MUST be gap-filled cleanly in Stage 06!
    #   - 2022.03: INTENTIONALLY MISSING -> Stage 06 MUST skip missing interval without crashing!
    #   - 2022.04 (DOY 25): S30 on 14TML (Clear, B04/Red=2000, B8A/Nnir=5000, RE1=1200, RE2=3200, RE3=4600)
    #   - 2022.05 (DOY 32): L30 on 14TML (Clear, B04/Red=1500, B05/Nnir=6000, Tir1=-300)
    _write_raw_granule("L30", "14TML", 2021, 360,
                       {"B02": 500, "B03": 800, "B04": 1000, "B05": 2000, "B06": 1500, "B07": 900, "B10": -500, "B11": -400},
                       fmask_val=64)  # Clear
    _write_raw_granule("S30", "14TNL", 2021, 360,
                       {"B02": 500, "B03": 800, "B04": 8500, "B05": 1200, "B06": 3200, "B07": 4600, "B08": 2000, "B8A": 8500, "B11": 1500, "B12": 900},
                       fmask_val=192)  # High Aerosol -> discarded in favor of Clear 14TML!

    # Week 2022.01: 3 Jan dates on 14TML (DOYs 1, 3, 5), all High Aerosol (fmask=192) -> retained in Stage 04/05, upgraded in Stage 06 to QA=33!
    for jan_doy, red_v in [(1, 8800), (3, 9000), (5, 9200)]:
        _write_raw_granule("S30", "14TML", 2022, jan_doy,
                           {"B02": 600, "B03": 900, "B04": red_v, "B05": 1100, "B06": 3000, "B07": 4200, "B08": 3500, "B8A": 3500, "B11": 1600, "B12": 900},
                           fmask_val=192)

    # Week 2022.02: cloudy (fmask=2) -> masked to -9999 -> gap-filled in Stage 06 (QA=31)!
    _write_raw_granule("L30", "14TML", 2022, 10,
                       {"B02": 9000, "B03": 9000, "B04": 9000, "B05": 9000, "B06": 9000, "B07": 9000, "B10": 100, "B11": 100},
                       fmask_val=2)

    # Week 2022.04: Clear S30 (provides RE1/RE2/RE3 + B04=2000 + B8A=5000 + B11=2000 + B12=1000)
    _write_raw_granule("S30", "14TML", 2022, 25,
                       {"B02": 500, "B03": 1000, "B04": 2000, "B05": 1000, "B06": 3000, "B07": 5000, "B08": 5000, "B8A": 5000, "B11": 2000, "B12": 1000},
                       fmask_val=64)

    # Week 2022.05: Clear L30 (B04=1500, B05=6000, B10=-300 sub-freezing!)
    _write_raw_granule("L30", "14TML", 2022, 32,
                       {"B02": 500, "B03": 900, "B04": 1500, "B05": 6000, "B06": 1800, "B07": 900, "B10": -300, "B11": -200},
                       fmask_val=64)

    # --- Stage 03: Preprocess raw L30+S30 granules via canonical MPI script ---
    for yr, tiles in [(2021, ["14TML", "14TNL"]), (2022, ["14TML"])]:
        for t in tiles:
            _run_cli([
                sys.executable, "script/hls/03_mpi_proc_utm_tile.py",
                "--base_indir", str(raw_dir), "--base_outdir", str(s03_dir),
                "-y", str(yr), "-t", t, "--with-overwrite",
            ], mpi_ranks=2)

    # --- Stage 04: Median composite via canonical CLI ---
    bands_hls = ["Blue", "Green", "Red", "RedEdge1", "RedEdge2", "RedEdge3", "Nnir", "Swir1", "Swir2", "Tir1"]
    for yr, tiles, nths in [(2021, ["14TML", "14TNL"], ["52"]), (2022, ["14TML"], ["1", "2", "4", "5"])]:
        for t in tiles:
            _run_cli([
                sys.executable, "script/hls/04_median_composite.py",
                "-i", str(s03_dir), "-o", str(s04_dir),
                "-y", str(yr), "-t", t, "-f", "1w",
                "-s", "20", "-sw", "20",
                "-b", *bands_hls, "--nth_of_frequencies", *nths, "--with-overwrite",
            ])

    # Verify January MetaDoy in Stage 04 output (DOY 3 median of {1,3,5}, NO cascading overwrite to 5!)
    s04_doy_01 = s04_dir / HlsDirUtil.build_path("", 2022, "14TML").lstrip("/") / "CF_1_Week" / "HLS.C30.T14TML.CF_1_Week.2022.01.MetaDoy-Red.tif"
    assert np.all(_read_tif(s04_doy_01)[0] == 3)

    # --- Stage 05: Degree tiling & UTM overlap QA mosaicking via canonical CLI ---
    for yr, nths in [(2021, ["52"]), (2022, ["1", "2", "4", "5"])]:
        _run_cli([
            sys.executable, "script/hls/05_deg_tiling.py",
            "-csv", str(csv_path), "-ishps", str(shp_dir),
            "-i", str(s04_dir / str(yr)), "-o", str(s05_dir / str(yr)),
            "-y", str(yr), "-t", "N40W100", "--rule", "CF_1_Week",
            "-s", "3", "-sw", "3", "-r", "0.001",
            "-b", *bands_hls, "--nth_of_frequencies", *nths, "--with-overwrite",
        ])

    # Verify Stage 05 overlap resolution: 2021.52 picked Clear 14TML (Red=1000, QA=1), NOT HA 14TNL (8500) or -32768!
    deg_52_red, nd_52, _ = _read_tif(s05_dir / "2021" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2021.52.Red.tif")
    deg_52_qa, _, _ = _read_tif(s05_dir / "2021" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2021.52.MetaQa-Red.tif")
    deg_52_tir, _, _ = _read_tif(s05_dir / "2021" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2021.52.Tir1.tif")
    assert deg_52_red.shape == (6, 6) and nd_52 == -9999
    assert np.all(deg_52_red == 1000) and np.all(deg_52_qa == 1)
    assert np.all(deg_52_tir == -500)  # Sub-freezing thermal survived Stages 03 -> 04 -> 05!

    # --- Stage 06: Cross-year exact-DOY gap filling via canonical CLI ---
    _run_cli([
        sys.executable, "script/hls/06_gap_fill.py",
        "-i", str(s05_dir), "-o", str(s06_dir),
        "-t", "N40W100", "--frequency", "1w",
        "--start_year_nth", "2021.52", "--end_year_nth", "2022.05",
        "-s", "3", "-sw", "3", "--with-individual-meta",
        "-b", *bands_hls, "--with-overwrite",
    ])

    # Independent Griffiths (2019) exact-DOY oracle for Stage 06:
    #   2021.52 Clear: Red=1000, DOY=360 (2021 non-leap = 365 days -> 5 days to Jan 0)
    #   2022.04 Clear: Red=2000, DOY=25  -> total delta = (365 - 360) + 25 = 30 days
    #   2022.01 (HA=9000): upgraded via Clear neighbors to cur_doy = round(7*0.5)=4 -> 1000 + (9/30)*1000 = 1300, QA=33!
    #   2022.02 (Cloud/-9999): filled via Clear neighbors (NO doy=-1 leak from 2022.01!) cur_doy = round(7*1.5)=10 -> 1000 + (15/30)*1000 = 1500, QA=31!
    f01_red = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2022.01.Red.tif")[0]
    f01_qa = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2022.01.MetaQa-Red.tif")[0]
    f02_red = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2022.02.Red.tif")[0]
    f02_qa = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaQa-Red.tif")[0]
    f02_doy = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaDoy-Red.tif")[0]
    f52_tir = _read_tif(s06_dir / "2021" / "N40W100" / "CF_1_Week" / "HLS.C30.N40W100.CF_1_Week.2021.52.Tir1.tif")[0]
    assert np.all(f01_red == 1300) and np.all(f01_qa == 33)
    assert np.all(f02_red == 1500) and np.all(f02_qa == 31) and np.all(f02_doy == -1)
    assert np.all(f52_tir == -500)  # Sub-freezing thermal survived Stage 06 too!

    # --- Stage 07: Calculate ALL 12 VIs via canonical MPI script ---
    for yr, nths in [(2021, ["52"]), (2022, ["1", "2", "4", "5"])]:
        _run_cli([
            sys.executable, "script/hls/07_mpi_cal_vi_in_tile.py",
            "-i", str(s06_dir / str(yr)), "-o", str(s06_dir / str(yr)),
            "-t", "N40W100", "-f", "1w", "-y", str(yr),
            "--nth_of_frequencies", *nths,
            "--vi_list", *const.ALL_VI_BAND_LIST, "--with-overwrite",
        ], mpi_ranks=2)

    # Verify Stage 07 outputs on 2022.04 against independent 12-VI oracle (HLS uses Nnir!)
    px_04 = dict(blue=500, green=1000, red=2000, re1=1000, re2=3000, re3=5000, nir=5000, swir1=2000, swir2=1000)
    oracle_04 = _oracle_all_12_vis(px_04)
    for vi_name in const.ALL_VI_BAND_LIST:
        v_arr, v_nd, v_dt = _read_tif(s06_dir / "2022" / "N40W100" / "CF_1_Week" / f"HLS.C30.N40W100.CF_1_Week.2022.04.{vi_name}.tif")
        assert v_dt == gdal.GDT_Int16 and v_nd == const.Int16_NoData
        assert abs(int(v_arr[3, 3]) - oracle_04[vi_name]) <= 1, f"HLS Stage 07 {vi_name}: got {v_arr[3,3]}, oracle {oracle_04[vi_name]}"

    # --- Stage 08: 54-feature temporal metrics via canonical CLI ---
    _run_cli([
        sys.executable, "script/hls/08_metrics_all.py",
        "-i", str(s06_dir), "-o", str(s08_dir), "-t", "N40W100",
        "-vi", "NDVI", "-f", "1w", "-b", "Red", "Nnir", "NDVI",
        "-start_year_nth", "2021.52", "-end_year_nth", "2022.05",
        "-s", "3", "-sw", "3", "--with-overwrite",
    ])

    # Verify Stage 08 Red.p50 & Red.p50.NDVI match independent oracle on actual Stage 06+07 series!
    met_dir = s08_dir / "2021.52-2022.05" / "N40W100" / "CF_1_Week"
    red_ts = np.array([
        _read_tif(s06_dir / f"{yr}" / "N40W100" / "CF_1_Week" / f"HLS.C30.N40W100.CF_1_Week.{yr}.{nth:02d}.Red.tif")[0][3, 3]
        for yr, nth in [(2021, 52), (2022, 1), (2022, 2), (2022, 4), (2022, 5)]
    ], dtype=np.float64)
    ndvi_ts = np.array([
        _read_tif(s06_dir / f"{yr}" / "N40W100" / "CF_1_Week" / f"HLS.C30.N40W100.CF_1_Week.{yr}.{nth:02d}.NDVI.tif")[0][3, 3]
        for yr, nth in [(2021, 52), (2022, 1), (2022, 2), (2022, 4), (2022, 5)]
    ], dtype=np.float64)
    exp_red_self = _oracle_27_metrics_1d(red_ts)
    exp_red_vi = _oracle_27_metrics_1d(red_ts, rank_vals=ndvi_ts)
    for sk in exp_red_self:
        got_s = int(_read_tif(met_dir / f"HLS.C30.N40W100.CF_1_Week.2021.52-2022.05.Red.{sk}.tif")[0][3, 3])
        got_v = int(_read_tif(met_dir / f"HLS.C30.N40W100.CF_1_Week.2021.52-2022.05.Red.{sk}.NDVI.tif")[0][3, 3])
        assert abs(got_s - exp_red_self[sk]) <= 1, f"Stage 08 Red.{sk}: got {got_s}, oracle {exp_red_self[sk]}"
        assert abs(got_v - exp_red_vi[sk]) <= 1, f"Stage 08 Red.{sk}.NDVI: got {got_v}, oracle {exp_red_vi[sk]}"


# ===========================================================================
# 3. FULL SENTINEL-2 (RAW N0400 .SAFE) -> CROP ML DOWNSTREAM CLI CHAIN
# ===========================================================================

def _build_full_s2_mtd_tl_xml(path: Path, tile: str, dt_str: str, nrows_10m: int, ncols_10m: int,
                              ulx: float, uly: float, epsg: int,
                              sza: float = 30.0, saa: float = 340.5, vza: float = 8.0) -> None:
    def _grid(val: float) -> str:
        row = " ".join(f"{val:.4f}" for _ in range(23))
        return "<Values_List>\n" + "\n".join(f"            <VALUES>{row}</VALUES>" for _ in range(23)) + "\n          </Values_List>"

    # Viewing angles for all 10 SR bands in S2_BANDS_ORDER (1..8, 11, 12), crossing 0/360 North seam!
    view_blocks = []
    for bid in (1, 2, 3, 4, 5, 6, 7, 8, 11, 12):
        vaa = 355.0 if bid % 2 == 1 else 5.0
        view_blocks.append(
            f'      <Viewing_Incidence_Angles_Grids bandId="{bid}" detectorId="1">\n'
            f'        <Zenith>{_grid(vza)}</Zenith>\n'
            f'        <Azimuth>{_grid(vaa)}</Azimuth>\n'
            f'      </Viewing_Incidence_Angles_Grids>'
        )
    xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-2A_Tile_ID xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/S2_PDI_Level-2A_Tile_Metadata.xsd">
  <n1:General_Info>
    <PVI_FILENAME>GRANULE/L2A_T{tile}_A000001_{dt_str}/QI_DATA/T{tile}_{dt_str}_PVI.jp2</PVI_FILENAME>
  </n1:General_Info>
  <n1:Geometric_Info>
    <Tile_Geocoding>
      <HORIZONTAL_CS_CODE>EPSG:{epsg}</HORIZONTAL_CS_CODE>
      <Size resolution="10"><NROWS>{nrows_10m}</NROWS><NCOLS>{ncols_10m}</NCOLS></Size>
      <Size resolution="20"><NROWS>{nrows_10m // 2}</NROWS><NCOLS>{ncols_10m // 2}</NCOLS></Size>
      <Geoposition resolution="10"><ULX>{ulx}</ULX><ULY>{uly}</ULY><XDIM>10</XDIM><YDIM>-10</YDIM></Geoposition>
      <Geoposition resolution="20"><ULX>{ulx}</ULX><ULY>{uly}</ULY><XDIM>20</XDIM><YDIM>-20</YDIM></Geoposition>
    </Tile_Geocoding>
    <Tile_Angles>
      <Sun_Angles_Grid>
        <Zenith><COL_STEP unit="m">5000</COL_STEP><ROW_STEP unit="m">5000</ROW_STEP>{_grid(sza)}</Zenith>
        <Azimuth><COL_STEP unit="m">5000</COL_STEP><ROW_STEP unit="m">5000</ROW_STEP>{_grid(saa)}</Azimuth>
      </Sun_Angles_Grid>
{chr(10).join(view_blocks)}
    </Tile_Angles>
  </n1:Geometric_Info>
</n1:Level-2A_Tile_ID>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml_text)


def test_full_s2_to_crop_ml_downstream_cli_chain(tmp_path):
    """
    Starts ONLY from raw synthetic Baseline N0400 Sentinel-2 L2A `.SAFE`
    directories (real JP2OpenJPEG bands + BOA +1000 offset + MTD_TL.xml + SCL)
    representing 3 agricultural classes (Corn, Soy, Bare/Other) + clouds + an
    out-of-swath NoData border. Executes the ENTIRE canonical S2 -> Crop ML
    pipeline via actual CLI scripts:
      S2 03 -> 04 -> 05 -> 06 -> 07_1/07_2 -> 08 -> 09 -> 10 -> 11 -> 12
      -> ML 01 -> 02 -> 03 -> 04 -> 4.2 (prob_to_class_with_mask)
    and verifies downstream BRDF physics, observation counts, gap filling, VIs,
    and final crop classification accuracy + 255 NoData preservation.
    """
    from awards.common import const

    s2_dir = tmp_path / "s2" / "2022"
    comp_dir = tmp_path / "s2" / "comp"
    all_obs_dir = tmp_path / "s2" / "all_obs"
    val_obs_dir = tmp_path / "s2" / "val_obs"
    deg_dir = tmp_path / "s2" / "deg"
    all_obs_deg = tmp_path / "s2" / "all_obs_deg"
    val_obs_deg = tmp_path / "s2" / "val_obs_deg"
    fill_dir = tmp_path / "s2" / "fill"
    met_dir = tmp_path / "s2" / "met"
    ml_dir = tmp_path / "ml"
    shp_dir = tmp_path / "shp"

    # WGS84 degree-tile test window: 18x18 pixels at 0.0005 deg (~50 m) inside [-100.009..-100.000, 40.000..40.009]
    _write_poly_shp(shp_dir / "N40W100.shp", -100.009, 40.000, -100.000, 40.009)
    csv_path = tmp_path / "deg_join.csv"
    csv_path.write_text("utm_tile,deg_tile\n14TNL,N40W100\n")

    # UTM 14N grid at 10m (160x160 = 1.6km x 1.6km) covering [-100.009..-100.000, 40.000..40.009]
    # Note: (-100.009, 40.009) in UTM 14N is ~ (413930 E, 4429230 N); (-100.000, 40.000) is ~ (414680 E, 4428220 N)
    # Use ulx=413600, uly=4429600, 160x160 @ 10m (covers 413600..415200 E, 4428000..4429600 N)
    ULX, ULY = 413600.0, 4429600.0
    H10, W10 = 160, 160
    H20, W20 = H10 // 2, W10 // 2
    geos10 = (ULX, 10.0, 0.0, ULY, 0.0, -10.0)
    geos20 = (ULX, 20.0, 0.0, ULY, 0.0, -20.0)

    # Spatial zones in UTM 10m (mapped into the 18x18 deg tile, rows 0..5 Corn, 6..11 Soy, 12..15 Other, 16..17 NoData):
    # Lat 40.009 -> y~4429230 (row ~37), Lat 40.006 -> y~4428895 (row ~70), Lat 40.003 -> y~4428560 (row ~104),
    # Lat 40.001 -> y~4428340 (row ~126), Lat 40.000 -> y~4428225 (row ~138).
    # So in 10m UTM rows:
    #   rows 0..69:    Corn  (early green-up: high B08=6000, low B11=1400, low B12=800)
    #   rows 70..103:  Soy   (late green-up / distinct SWIR: B08=4000, B11=3200, B12=2200)
    #   rows 104..125: Other (bare soil: low B08=2200, high B11=4500, high B12=3800)
    #   rows 126..159: Out-of-swath NoData (DN=0 before N0400 -> 0 after harmonize, SCL=0 -> Cld=255!)
    def _create_safe(date_str: str, period_idx: int, *, cloudy_soy: bool = False):
        safe_name = f"S2A_MSIL2A_{date_str}T170000_N0400_R126_T14TNL_{date_str}T210000.SAFE"
        gran_sub = f"L2A_T14TNL_A000001_{date_str}T170000"
        safe_root = s2_dir / "14TNL" / safe_name
        gdir = safe_root / "GRANULE" / gran_sub
        r10_dir = gdir / "IMG_DATA" / "R10m"
        r20_dir = gdir / "IMG_DATA" / "R20m"
        prefix = f"T14TNL_{date_str}T170000"

        _build_full_s2_mtd_tl_xml(gdir / "MTD_TL.xml", "14TNL", f"{date_str}T170000", H10, W10, ULX, ULY, 32614)

        # Seasonal modulation across periods 13, 14, [15 missing], 16, 17 (in physical SR DN, before adding N0400 +1000)
        p_off = (period_idx - 13) * 150
        band_profiles = {
            # band: (corn, soy, other)
            "B02": (400,  500,  1400),
            "B03": (700,  800,  1800),
            "B04": (600,  1100, 2200),
            "B05": (1100, 1400, 2300),
            "B06": (3200, 2600, 2400),
            "B07": (4600, 3400, 2500),
            "B08": (5600 + p_off, 3600 + 2 * p_off, 2100),
            "B8A": (5600 + p_off, 3600 + 2 * p_off, 2100),
            "B11": (1400, 3200 - p_off // 2, 4600),
            "B12": (800,  2200 - p_off // 2, 3800),
        }

        def _make_zone_arr(h: int, w: int, vals_3: tuple[int, int, int], add_offset: bool = True) -> np.ndarray:
            scale = h // 160 if h >= 160 else 1
            r1, r2, r3 = (70, 104, 126) if h == 160 else (35, 52, 63)
            arr = np.zeros((h, w), dtype=np.uint16)
            off = 1000 if add_offset else 0  # N0400 BOA_ADD_OFFSET = +1000!
            arr[:r1, :] = vals_3[0] + off
            arr[r1:r2, :] = vals_3[1] + off
            arr[r2:r3, :] = vals_3[2] + off
            # Out-of-swath rows r3..h stay 0 (< 1000 -> MUST harmonize to 0, NOT 32767!)
            return arr

        # Write 10m bands + AOT_10m.jp2 (needed for prefix discovery)
        for b in const.S2_SR_LIST_10m:
            _write_raster(r10_dir / f"{prefix}_{b}_10m.jp2", _make_zone_arr(H10, W10, band_profiles[b]),
                          gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos10, epsg=32614, driver_name="JP2OpenJPEG")
        _write_raster(r10_dir / f"{prefix}_AOT_10m.jp2", np.full((H10, W10), 100, dtype=np.uint16),
                      gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos10, epsg=32614, driver_name="JP2OpenJPEG")

        # Write 20m bands + SCL_20m.jp2
        for b in const.S2_SR_LIST_20m:
            _write_raster(r20_dir / f"{prefix}_{b}_20m.jp2", _make_zone_arr(H20, W20, band_profiles[b]),
                          gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos20, epsg=32614, driver_name="JP2OpenJPEG")
        scl = np.zeros((H20, W20), dtype=np.uint8)
        scl[:35, :] = 4   # vegetation (clear)
        scl[35:52, :] = 9 if cloudy_soy else 4  # high-prob cloud (9) on soy when cloudy_soy=True!
        scl[52:63, :] = 5  # bare soil (clear)
        # rows 63..80 stay 0 (NoData -> 255 in cloud mask!)
        _write_raster(r20_dir / f"{prefix}_SCL_20m.jp2", scl,
                      gdal_dtype=gdal.GDT_Byte, nodata=None, geos=geos20, epsg=32614, driver_name="JP2OpenJPEG")

    # Create 5 scenes across 10-day periods 13, 14, [15 missing -> gap fill!], 16, 17
    # Period 13: DOY 125 (2022-05-05); Period 14: DOY 135 (2022-05-15, Soy clouded -> gap-filled from 13 & 16!);
    # Period 16: DOY 155 (2022-06-04); Period 17: DOY 165 (2022-06-14)
    _create_safe("20220505", 13, cloudy_soy=False)
    _create_safe("20220515", 14, cloudy_soy=True)
    _create_safe("20220604", 16, cloudy_soy=False)
    _create_safe("20220614", 17, cloudy_soy=False)

    # --- Stage 03: Preprocess all .SAFE directories (N0400 harmonize + angles + real Fmask+SCL + SR) ---
    _run_cli([
        sys.executable, "script/s2/03_mpi_proc_safes.py",
        "--indir", str(s2_dir / "14TNL"), "--with-overwrite",
    ], mpi_ranks=2)

    # --- Stage 04: MPI BRDF/NBAR correction ---
    _run_cli([
        sys.executable, "script/s2/04_mpi_proc_safes_nbar.py",
        "--indir", str(s2_dir / "14TNL"), "-s", "80", "-sw", "80", "--with-overwrite",
    ], mpi_ranks=2)

    # Spot-check Stage 04 NBAR on 20220505 B08 Corn pixel against independent Lucht(2000)/Roy(2017) oracle!
    safe0 = s2_dir / "14TNL" / "S2A_MSIL2A_20220505T170000_N0400_R126_T14TNL_20220505T210000.SAFE"
    r10_out = safe0 / "GRANULE" / "L2A_T14TNL_A000001_20220505T170000" / "IMG_DATA" / "R10m" / "out"
    nbar_b08, nd_nb, dt_nb = _read_tif(r10_out / "T14TNL_20220505T170000_NBAR_B08_10m.tif")
    assert dt_nb == gdal.GDT_Int16 and nd_nb == const.Int16_NoData
    # B08 has bandId=7 -> vaa=355 deg, vza=8 deg, sza=30 deg, saa=340.5 deg, harmonized Corn SR = 5600!
    exp_nbar_b08 = _oracle_brdf_nbar(5600.0, 30.0, 340.5, 8.0, 355.0, "B08")
    assert abs(int(nbar_b08[20, 20]) - exp_nbar_b08) <= 2, f"Stage 04 NBAR_B08={nbar_b08[20,20]}, oracle={exp_nbar_b08}"
    assert int(nbar_b08[140, 20]) == const.Int16_NoData  # Out-of-swath harmonized 0 -> -32768!

    # --- Stage 05: Apply [0,10000] range limit + Fmask/SCL union cloud mask ---
    _run_cli([
        sys.executable, "script/s2/05_mpi_proc_safes_nbar_with_mask.py",
        "--indir", str(s2_dir / "14TNL"), "--with-overwrite",
    ], mpi_ranks=2)

    # --- Stage 06: MPI UTM median composite ---
    nbar_bands = ["NBAR_B02", "NBAR_B03", "NBAR_B04", "NBAR_B05", "NBAR_B06", "NBAR_B07", "NBAR_B08", "NBAR_B11", "NBAR_B12"]
    _run_cli([
        sys.executable, "script/s2/06_mpi_median_composite.py",
        "-i", str(s2_dir / "14TNL"), "-r", "10m", "-f", "10d",
        "-o", str(comp_dir / "14TNL" / "10d.10m"),
        "-s", "80", "-sw", "80",
        "--band_suffix", "_Masked", "--with-simple-out-band", "--with-nbar",
        "-b", *nbar_bands, "--nth_of_frequencies", "13", "14", "16", "17", "--with-overwrite",
    ], mpi_ranks=2)

    # --- Stages 07_1 & 07_2: AllObs & ValidObs ---
    _run_cli([
        sys.executable, "script/s2/07_1_mpi_all_obs_composite.py",
        "-i", str(s2_dir / "14TNL"), "-r", "10m", "-f", "10d",
        "-o", str(all_obs_dir / "14TNL" / "10d.10m"),
        "-s", "80", "-sw", "80", "--nth_of_frequencies", "13", "14", "16", "17", "--with-overwrite",
    ], mpi_ranks=2)
    _run_cli([
        sys.executable, "script/s2/07_2_mpi_valid_obs_composite.py",
        "-i", str(s2_dir / "14TNL"), "-r", "10m", "-f", "10d",
        "-o", str(val_obs_dir / "14TNL" / "10d.10m"),
        "-s", "80", "-sw", "80", "--nth_of_frequencies", "13", "14", "16", "17", "--with-overwrite",
    ], mpi_ranks=2)

    # --- Stage 08 & 09: MPI Degree Tiling (spectral + ValidObs) ---
    _run_cli([
        sys.executable, "script/s2/08_mpi_deg_tiling.py",
        "-csv", str(csv_path), "-ishps", str(shp_dir),
        "-i", str(comp_dir), "-o", str(deg_dir),
        "-t", "N40W100", "--rule", "10d.10m", "-r", "0.0005",
        "-s", "9", "-sw", "9", "-b", *nbar_bands, "--with-nbar", "--with-overwrite",
    ], mpi_ranks=2)
    _run_cli([
        sys.executable, "script/s2/09_mpi_deg_tiling_obs.py",
        "-csv", str(csv_path), "-ishps", str(shp_dir),
        "-i", str(val_obs_dir), "-o", str(val_obs_deg),
        "-t", "N40W100", "--rule", "10d.10m", "-r", "0.0005",
        "-s", "9", "-sw", "9", "-y", "2022", "-b", "ValidObs",
        "--nth_of_frequencies", "13", "14", "16", "17", "--with-overwrite",
    ], mpi_ranks=2)

    # Verify ValidObs on period 14: Corn (row 2) = 1 clear obs; clouded Soy (row 8) = 0; out-of-swath border (row 17) = 255!
    vo14, nd_vo, _ = _read_tif(val_obs_deg / "N40W100" / "10d.10m" / "S2.N40W100.CF_10_Day.10m.2022.14.ValidObs.tif")
    assert vo14.shape == (18, 18) and nd_vo == 255
    assert vo14[2, 9] == 1 and vo14[8, 9] == 0 and vo14[17, 9] == 255

    # --- Stage 10: MPI Exact-DOY Linear Gap Filling (fills clouded Soy at period 14, skips missing period 15!) ---
    _run_cli([
        sys.executable, "script/s2/10_mpi_linear_gap_fill.py",
        "-i", str(deg_dir / "N40W100" / "10d.10m"),
        "-o", str(fill_dir / "N40W100" / "10d.10m"),
        "-r", "10m", "-f", "10d", "-y", "2022",
        "-s", "9", "-sw", "9", "--nth_of_frequencies", "13", "14", "16", "17",
        "--with-nbar", "--with-individual-meta", "-b", *nbar_bands, "--with-overwrite",
    ], mpi_ranks=2)

    # Verify clouded Soy pixel at period 14 was actually gap-filled (no longer -32768!) while NoData row 17 stayed -32768!
    gf14_b08 = _read_tif(fill_dir / "N40W100" / "10d.10m" / "S2.N40W100.CF_10_Day.10m.2022.14.NBAR_B08.tif")[0]
    gf14_doy = _read_tif(fill_dir / "N40W100" / "10d.10m" / "S2.N40W100.CF_10_Day.10m.2022.14.MetaDoy-NBAR_B08.tif")[0]
    assert gf14_b08[8, 9] > 3000 and gf14_doy[8, 9] == -1  # Gap-filled Soy!
    assert gf14_b08[17, 9] == const.Int16_NoData           # Out-of-swath stays NoData!

    # --- Stage 11: MPI VI calculation on Stage 10 outputs ---
    _run_cli([
        sys.executable, "script/s2/11_mpi_cal_vi_in_tile.py",
        "-i", str(fill_dir), "-o", str(fill_dir),
        "-t", "N40W100", "-r", "10m", "-f", "10d", "-y", "2022",
        "--nth_of_frequencies", "13", "14", "16", "17",
        "--with-nbar", "--vi_list", "NDVI", "EVI", "REP", "SWSW", "--with-overwrite",
    ], mpi_ranks=2)

    # --- Stage 12: 54-feature temporal metrics via canonical CLI ---
    _run_cli([
        sys.executable, "script/s2/12_metrics_all.py",
        "-i", str(fill_dir), "-o", str(met_dir), "-t", "N40W100",
        "-vi", "NBAR_NDVI", "-f", "10d",
        "-b", "NBAR_B08", "NBAR_B11", "NBAR_B12", "NBAR_NDVI",
        "-start_year_nth", "2022.13", "-end_year_nth", "2022.17",
        "-s", "9", "-sw", "9", "--with-nbar", "--with-overwrite",
    ])

    # --- Crop ML Steps 01 -> 02 -> 03 -> 04 -> 4.2 on Stage 12's ACTUAL output GeoTIFFs ---
    stage12_dir = met_dir / "2022.13-2022.17" / "N40W100" / "CF_10_Day"
    # Build ground-truth reference maps directly from the actual Stage 12 spatial geometry (18x18 deg tile)
    b08_p50, _, _ = _read_tif(stage12_dir / "S2.N40W100.CF_10_Day.2022.13-2022.17.NBAR_B08.p50.tif")
    b11_p50, _, _ = _read_tif(stage12_dir / "S2.N40W100.CF_10_Day.2022.13-2022.17.NBAR_B11.p50.tif")
    valid_mask = b08_p50 != const.Int16_NoData
    # True physical class zones (Corn: B08>5000 & B11<2200; Soy: 3000<B08<5000; Other: B08<3000)
    true_cls = np.full(b08_p50.shape, 255, dtype=np.uint8)
    true_cls[valid_mask & (b08_p50 > 5000)] = 1  # Corn
    true_cls[valid_mask & (b08_p50 >= 3000) & (b08_p50 <= 5000)] = 2  # Soy
    true_cls[valid_mask & (b08_p50 < 3000)] = 0  # Other
    assert np.sum(true_cls == 1) >= 20 and np.sum(true_cls == 2) >= 20 and np.sum(true_cls == 0) >= 15 and np.sum(true_cls == 255) >= 10

    ref_ds = gdal.Open(str(stage12_dir / "S2.N40W100.CF_10_Day.2022.13-2022.17.NBAR_B08.p50.tif"))
    ref_geos = ref_ds.GetGeoTransform()
    ref_ds = None
    corn_ref = _write_raster(ml_dir / "ref" / "corn.tif", np.where(true_cls == 255, 255, (true_cls == 1).astype(np.uint8)),
                             gdal_dtype=gdal.GDT_Byte, nodata=255, geos=ref_geos, epsg=4326)
    soy_ref = _write_raster(ml_dir / "ref" / "soy.tif", np.where(true_cls == 255, 255, (true_cls == 2).astype(np.uint8)),
                            gdal_dtype=gdal.GDT_Byte, nodata=255, geos=ref_geos, epsg=4326)

    feat_conf = ml_dir / "feats.ini"
    feats_block = "\n".join(f"    {f}" for f in [
        "NBAR_B08.p50", "NBAR_B08.p50.NBAR_NDVI", "NBAR_B11.p50", "NBAR_B12.p50", "NBAR_NDVI.p50",
    ])
    feat_conf.write_text(f"[met]\nfeatures =\n{feats_block}\n\n[train]\nfeatures =\n{feats_block}\n")

    train_dir = ml_dir / "train"
    pred_dir = ml_dir / "pred"
    for crop, ref_tif in [("corn", corn_ref), ("soy", soy_ref)]:
        # Step 01: Extract training pixels
        _run_cli([
            sys.executable, "script/crop_classification/01_extract_training_pixels.py",
            "-indir_met", str(stage12_dir), "-tile_id", "N40W100", "-o", str(train_dir),
            "-tgt", ref_tif, "-c", str(feat_conf),
            "-pos_pct", "0.8", "-neg_pct", "0.5", "-y", "2022", "-tgt_clz", crop, "--tgt_code", "1",
        ])
        csv_file = train_dir / f"N40W100.p0.8.n0.5.{crop}.csv"
        assert csv_file.exists()

        # Step 02: Train RF model
        _run_cli([
            sys.executable, "script/crop_classification/02_train.py",
            "-i", str(csv_file), "-c", str(feat_conf), "-n", f"rfc.{crop}", "-o", str(train_dir),
            "-max_depth", "8", "-max_features", "sqrt", "-min_samples_leaf", "2",
            "-min_samples_split", "2", "-n_estimators", "25", "-n_jobs", "1", "--with-overwrite",
        ])

        # Step 03: MPI Predict
        _run_cli([
            sys.executable, "script/crop_classification/03_mpi_predict.py",
            "-t", "N40W100", "-indir_met", str(stage12_dir),
            "-im", str(train_dir / f"rfc.{crop}.model"), "-c", str(feat_conf),
            "-ot", str(pred_dir / f"N40W100.{crop}.pred.tif"),
            "-s", "9", "-sw", "9",
            "--with-prob", "-ot_prob", str(pred_dir / f"N40W100.{crop}.prob.tif"),
            "--with-prob-se", "-ot_prob_se", str(pred_dir / f"N40W100.{crop}.prob_se.tif"),
            "--tgt_class_code", "1", "--n_jobs", "1", "--with-overwrite",
        ], mpi_ranks=2)

    # Step 04.1: MPI Aggregate
    agg_yml = pred_dir / "N40W100.agg.yml"
    agg_yml.write_text(f"""tile: N40W100
binary_class:
  - idx: 1
    name: corn
    prob_file: {pred_dir / 'N40W100.corn.prob.tif'}
    prob_se_file: {pred_dir / 'N40W100.corn.prob_se.tif'}
  - idx: 2
    name: soy
    prob_file: {pred_dir / 'N40W100.soy.prob.tif'}
    prob_se_file: {pred_dir / 'N40W100.soy.prob_se.tif'}
aggregate_class:
  mask_file: {pred_dir / 'N40W100.agg.mask.tif'}
  prob_file: {pred_dir / 'N40W100.agg.prob.tif'}
  prob_se_file: {pred_dir / 'N40W100.agg.prob_se.tif'}
""")
    _run_cli([
        sys.executable, "script/crop_classification/04_mpi_aggregate.py",
        "-c", str(agg_yml), "-s", "9", "-sw", "9", "--with-overwrite",
    ], mpi_ranks=2)

    # Step 04.2: Threshold aggregated probability to final crop map
    final_map = pred_dir / "N40W100.agg.pred.tif"
    _run_cli([
        sys.executable, "-m", "awards.ml.rf.prob_to_class_with_mask",
        "-i", str(pred_dir / "N40W100.agg.prob.tif"),
        "-m", str(pred_dir / "N40W100.agg.mask.tif"),
        "-class_ids", "1", "2", "-prob_thresholds", "50", "50",
        "-o", str(final_map), "--with-overwrite",
    ])

    # Legitimate downstream acceptance check on final crop map!
    pred_cls, nd_final, dt_final = _read_tif(final_map)
    assert dt_final == gdal.GDT_Byte and nd_final == 255
    # 100% of out-of-swath NoData pixels MUST remain 255 (NOT turned into Corn=1 or Other=0!)
    assert np.all(pred_cls[true_cls == 255] == 255)
    # Valid pixels MUST recover Corn(1), Soy(2), Other(0) with >= 95% accuracy!
    valid_acc = float(np.mean(pred_cls[true_cls != 255] == true_cls[true_cls != 255]))
    assert valid_acc >= 0.95, f"Downstream S2->ML crop accuracy too low: {valid_acc:.3f}"
