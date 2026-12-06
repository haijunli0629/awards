from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

gdal = pytest.importorskip("osgeo.gdal")
ogr = pytest.importorskip("osgeo.ogr")
osr = pytest.importorskip("osgeo.osr")

gdal.UseExceptions()
ogr.UseExceptions()

# Roy et al. (2017a, RSE 193:244-255; 2017b, RSE 199:1-16) MODIS RTLSR parameters
_ROY2017_PARAMS: dict[str, tuple[float, float, float]] = {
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
    """Independent Lucht, Schaaf & Strahler (2000) RTLSR reflectance (Eq. 38-42)."""
    f_iso, f_vol, f_geo = _ROY2017_PARAMS[band]
    ti = math.radians(sza_deg)
    tv = math.radians(vza_deg)
    phi = math.radians(raa_deg)

    cos_xi = max(-1.0, min(1.0, math.cos(ti) * math.cos(tv) + math.sin(ti) * math.sin(tv) * math.cos(phi)))
    xi = math.acos(cos_xi)

    k_vol = ((math.pi / 2.0 - xi) * cos_xi + math.sin(xi)) / (math.cos(ti) + math.cos(tv)) - math.pi / 4.0

    sec_ti = 1.0 / math.cos(ti)
    sec_tv = 1.0 / math.cos(tv)
    d_val = math.sqrt(math.tan(ti) ** 2 + math.tan(tv) ** 2 - 2.0 * math.tan(ti) * math.tan(tv) * math.cos(phi))
    cos_t = max(
        -1.0,
        min(1.0, 2.0 * math.sqrt(d_val * d_val + (math.tan(ti) * math.tan(tv) * math.sin(phi)) ** 2) / (sec_ti + sec_tv)),
    )
    t_val = math.acos(cos_t)
    overlap = (1.0 / math.pi) * (t_val - math.sin(t_val) * cos_t) * (sec_ti + sec_tv)
    k_geo = overlap - sec_ti - sec_tv + 0.5 * (1.0 + cos_xi) * sec_ti * sec_tv
    return f_iso + f_vol * k_vol + f_geo * k_geo


def _oracle_brdf_nbar(
    sr_dn: float,
    sza_deg: float,
    saa_deg: float,
    vza_deg: float,
    vaa_deg: float,
    band: str,
) -> int:
    raa = abs((saa_deg - vaa_deg) % 360.0)
    if raa > 180.0:
        raa = 360.0 - raa
    c_factor = _oracle_rtlsr_rho(sza_deg, 0.0, 0.0, band) / _oracle_rtlsr_rho(sza_deg, vza_deg, raa, band)
    return int(round(c_factor * sr_dn))


def _oracle_all_12_vis(b: dict[str, float]) -> dict[str, int | None]:
    """Independent published formulas for all 12 vegetation indices from scaled DN."""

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
    nirv_val = int(round(nirv_val * 10000.0)) if (nirv_val is not None and -1.0 <= nirv_val <= 1.0) else None
    ireci_val = None if (RE1 == 0 or RE2 == 0) else ((RE3 - R) * 1e-4 * RE2) / RE1
    ireci_val = int(round(ireci_val * 10000.0)) if (ireci_val is not None and -3.0 <= ireci_val <= 3.0) else None
    rep_val = None if (RE2 - RE1) == 0 else 705.0 + 35.0 * (((RE3 + R) / 2.0 - RE1) / (RE2 - RE1))
    rep_val = int(round(rep_val)) if (rep_val is not None and 0.0 <= rep_val <= 10000.0) else None

    return {
        "NDVI": _ratio(NIR - R, NIR + R),
        "NDWI": _ratio(NIR - SW1, NIR + SW1),
        "SWSW": _ratio(SW1 - SW2, SW1 + SW2),
        "NDTI": _ratio(SW1 - SW2, SW1 + SW2),
        "NBR": _ratio(NIR - SW2, NIR + SW2),
        "NDBI": _ratio(SW1 - NIR, SW1 + NIR),
        "NDSI": _ratio(G - SW1, G + SW1),
        "EVI": _ratio(2.5 * (NIR - R) * 1e-4, evi_den),
        "SAVI": _ratio(1.5 * (NIR - R) * 1e-4, savi_den),
        "NIRv": nirv_val,
        "IRECI": ireci_val,
        "REP": rep_val,
    }


def _oracle_27_metrics_1d(
    vals: np.ndarray,
    rank_vals: np.ndarray | None = None,
    nodata: int = -32768,
) -> dict[str, int]:
    """Independent pure-NumPy implementation of the 27 spectral-temporal / VI-ranked metrics."""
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
        idx_map = {
            "smin": i_smin, "p10": i_p10, "p25": i_p25,
            "p50": i_p50, "p75": i_p75, "p90": i_p90, "smax": i_smax,
        }
        anchors = {k: (ordered_band[idx] if idx is not None else np.nan) for k, idx in idx_map.items()}
        out = {k: (nodata if not np.isfinite(v) else int(np.rint(v))) for k, v in anchors.items()}

        def _span_stats(lo_i: int | None, hi_i: int | None):
            if lo_i is None or hi_i is None:
                return nodata, nodata
            if lo_i > hi_i:
                lo_i, hi_i = hi_i, lo_i
            sub = ordered_band[lo_i : hi_i + 1]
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


def _oracle_rf_proba_with_se(model: Any, X: np.ndarray, tgt_class_code: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Independent pure-sklearn/NumPy oracle for RF mean probability and across-tree SE (std ddof=0)."""
    x_arr = np.asarray(X, dtype=np.float32)
    classes = list(model.classes_)
    tgt_idx = classes.index(tgt_class_code)
    prob = model.predict_proba(x_arr)[:, tgt_idx].astype(np.float64)

    tree_probs: list[np.ndarray] = []
    if hasattr(model, "calibrated_classifiers_"):
        for cal_clf in model.calibrated_classifiers_:
            est = cal_clf.estimator
            fold_idx = list(est.classes_).index(tgt_class_code)
            for tree in est.estimators_:
                tree_probs.append(tree.predict_proba(x_arr)[:, fold_idx])
    else:
        for tree in model.estimators_:
            tree_probs.append(tree.predict_proba(x_arr)[:, tgt_idx])

    se = np.std(np.stack(tree_probs, axis=0), axis=0, ddof=0).astype(np.float64)
    return prob, se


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


def _build_full_s2_mtd_tl_xml(
    path: Path,
    tile: str,
    dt_str: str,
    nrows_10m: int,
    ncols_10m: int,
    ulx: float,
    uly: float,
    epsg: int,
    sza: float = 30.0,
    saa: float = 340.5,
    vza: float = 8.0,
) -> None:
    def _grid(val: float) -> str:
        row = " ".join(f"{val:.4f}" for _ in range(23))
        return "<Values_List>\n" + "\n".join(f"            <VALUES>{row}</VALUES>" for _ in range(23)) + "\n          </Values_List>"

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
