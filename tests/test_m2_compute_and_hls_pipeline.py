from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from osgeo import gdal, ogr, osr

from awards.common import const
from awards.common.intervals import CompositeFrequency, CompositeInterval
from awards.compute import (
    ALL_VI_NAMES,
    SELF_METRIC_NAMES,
    all_metric_names,
    compute_all_metrics,
    compute_metrics_for_bands,
    compute_self_metrics,
    compute_vi,
    compute_vis,
    count_observations,
    decode_hls_fmask,
    deg_tile_overlap_medoid,
    deg_tile_overlap_obs,
    is_hls_thermal_band,
    linear_gap_fill,
    mask_hls_band,
    medoid_composite,
    shift_interval,
)
from awards.pipelines import run_hls_from_yaml, run_hls_pipeline
from awards.pipelines.common import parse_interval_spec, read_utm_tiles_from_csv
from fixtures import _oracle_27_metrics_1d, _oracle_all_12_vis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _wkt(epsg: int) -> str:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def _write_tif(
    path: Path,
    arr: np.ndarray,
    *,
    gdal_dtype: int,
    nodata: int | float,
    geos: tuple[float, float, float, float, float, float],
    epsg: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), cols, rows, 1, gdal_dtype, options=["COMPRESS=LZW", "TILED=YES"]
    )
    ds.SetGeoTransform(geos)
    ds.SetProjection(_wkt(epsg))
    band = ds.GetRasterBand(1)
    band.WriteArray(arr)
    band.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None
    return path


def _write_poly_shp(path: Path, minx: float, miny: float, maxx: float, maxy: float) -> Path:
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
    return path


@pytest.mark.parametrize("dev_str", _available_devices())
def test_hls_fmask_exhaustive_and_masking(dev_str: str):
    dev = torch.device(dev_str)
    all_bytes = torch.arange(256, dtype=torch.uint8, device=dev)
    cld_t, qa_t = decode_hls_fmask(all_bytes)
    cld = cld_t.cpu().numpy()
    qa = qa_t.cpu().numpy()

    for b in range(256):
        if b == 255:
            exp_cld, exp_qa = 255, 255
        elif (b & 0x1F) != 0:
            exp_cld, exp_qa = 1, 0
        elif (b & 0xC0) == 0xC0:
            exp_cld, exp_qa = 0, 2
        else:
            exp_cld, exp_qa = 0, 1
        assert int(cld[b]) == exp_cld, f"Fmask cld byte {b}: got {cld[b]}, expected {exp_cld}"
        assert int(qa[b]) == exp_qa, f"Fmask qa byte {b} (0b{b:08b}): got {qa[b]}, expected {exp_qa}"

    # Signed out-of-range (-9999) and float NaN Fmask must decode as 255 (NoData), NOT 0 (Clear)
    bad_fmask = torch.tensor([-9999, 300, 64], dtype=torch.int16, device=dev)
    c_bad, q_bad = decode_hls_fmask(bad_fmask)
    assert c_bad.cpu().tolist() == [255, 255, 0]
    assert q_bad.cpu().tolist() == [255, 255, 1]

    # S30 B10/B11 are optical (Cirrus/SWIR1), ONLY L30 B10/B11 and Tir1/Tir2 are thermal!
    assert is_hls_thermal_band("Tir1") and is_hls_thermal_band("tir2")
    assert is_hls_thermal_band("B10", sensor="L30") and is_hls_thermal_band("B11", sensor="L30")
    assert not is_hls_thermal_band("B10", sensor="S30") and not is_hls_thermal_band("B11", sensor="S30")
    assert not is_hls_thermal_band("B11")

    cld_grid = torch.tensor([[0, 0, 1, 255, 0, 0]], dtype=torch.uint8, device=dev)
    vals = torch.tensor([[-500, 3000, 2000, 1500, 12000, -9999]], dtype=torch.int16, device=dev)

    opt_masked = mask_hls_band(vals, cld_grid, band_name="Red", nodata=-9999).cpu().numpy()[0]
    assert opt_masked.tolist() == [-9999, 3000, -9999, -9999, -9999, -9999]

    s30_swir = mask_hls_band(vals, cld_grid, band_name="B11", sensor="S30", nodata=-9999).cpu().numpy()[0]
    assert s30_swir.tolist() == [-9999, 3000, -9999, -9999, -9999, -9999]

    tir_masked = mask_hls_band(vals, cld_grid, band_name="Tir1", nodata=-9999).cpu().numpy()[0]
    assert tir_masked.tolist() == [-500, 3000, -9999, -9999, -9999, -9999]


@pytest.mark.parametrize("dev_str", _available_devices())
def test_medoid_obs_and_deg_overlap(dev_str: str):
    dev = torch.device(dev_str)
    stack = torch.tensor(
        [
            [[1000, -9999, -9999, -9999]],
            [[9000, 5000, -9999, -9999]],
            [[1200, -9999, -9999, -9999]],
            [[1400, 7000, -9999, -9999]],
        ],
        dtype=torch.int16,
        device=dev,
    )
    qa = torch.tensor(
        [
            [[1, 0, 0, 255]],
            [[2, 2, 0, 255]],
            [[1, 0, 0, 255]],
            [[1, 2, 0, 255]],
        ],
        dtype=torch.uint8,
        device=dev,
    )
    doys = [1, 2, 3, 5]

    res = medoid_composite(stack, qa=qa, doys=doys, invalid_values=(-9999,), nodata=-9999)
    assert res.value.cpu().numpy()[0].tolist() == [1200, 5000, -9999, -9999]
    assert res.meta_idx.cpu().numpy()[0].tolist() == [2, 1, -32768, -32768]
    assert res.meta_doy is not None and res.meta_doy.cpu().numpy()[0].tolist() == [3, 2, -32768, -32768]
    assert res.meta_qa is not None and res.meta_qa.cpu().numpy()[0].tolist() == [1, 2, 255, 255]

    # Regression: QA=0 (cloud) and QA=255 (NoData) must NEVER leak into medoid even with non-nodata SR values!
    unmasked_stack = torch.tensor([[[1000]], [[9000]], [[9500]]], dtype=torch.int16, device=dev)
    cloud_qa = torch.tensor([[[1]], [[0]], [[0]]], dtype=torch.uint8, device=dev)
    res_cld = medoid_composite(unmasked_stack, qa=cloud_qa, nodata=-9999)
    assert int(res_cld.value.cpu().item()) == 1000
    assert res_cld.meta_qa is not None and int(res_cld.meta_qa.cpu().item()) == 1

    # Regression: count_observations clamps K >= 255 to 254 (never wraps or collides with 255 NoData!)
    big_cld = torch.zeros((260, 1, 2), dtype=torch.uint8, device=dev)
    big_cld[:, 0, 1] = 255
    big_all, big_val = count_observations(big_cld)
    assert big_all.cpu().numpy()[0].tolist() == [254, 255]
    assert big_val.cpu().numpy()[0].tolist() == [254, 255]

    cld = torch.where(qa == 255, 255, torch.where(qa == 0, 1, 0)).to(torch.uint8)
    all_obs, valid_obs = count_observations(cld)
    assert all_obs.cpu().numpy()[0].tolist() == [4, 4, 4, 255]
    assert valid_obs.cpu().numpy()[0].tolist() == [4, 2, 0, 255]

    lut_id = torch.arange(4, dtype=torch.int32, device=dev).reshape(2, 2)
    lut_partial = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32, device=dev)
    va = torch.full((2, 2), 1000, dtype=torch.int16, device=dev)
    vb = torch.full((2, 2), 8500, dtype=torch.int16, device=dev)
    da = torch.full((2, 2), 360, dtype=torch.int16, device=dev)
    db = torch.full((2, 2), 361, dtype=torch.int16, device=dev)
    qa_a = torch.full((2, 2), 1, dtype=torch.uint8, device=dev)
    qa_b = torch.full((2, 2), 2, dtype=torch.uint8, device=dev)

    ov = deg_tile_overlap_medoid([va, vb], [lut_partial, lut_id], utm_doys=[da, db], utm_qas=[qa_a, qa_b])
    assert ov.value.cpu().numpy().tolist() == [[1000, 1000], [8500, 8500]]
    assert ov.meta_doy is not None and ov.meta_doy.cpu().numpy().tolist() == [[360, 360], [361, 361]]
    assert ov.meta_qa is not None and ov.meta_qa.cpu().numpy().tolist() == [[1, 1], [2, 2]]

    obs_a = torch.tensor([[0, 2], [5, 5]], dtype=torch.uint8, device=dev)
    obs_b = torch.tensor([[255, 1], [3, 255]], dtype=torch.uint8, device=dev)
    ov_obs = deg_tile_overlap_obs([obs_a, obs_b], [lut_partial, lut_id])
    assert ov_obs.cpu().numpy().tolist() == [[0, 2], [3, 255]]


@pytest.mark.parametrize("dev_str", _available_devices())
def test_gap_fill_cross_year_leap_qa_and_regressions(dev_str: str):
    dev = torch.device(dev_str)
    cf = CompositeFrequency.CF_1_Week

    intvs = [
        CompositeInterval(2020, 52, cf),
        CompositeInterval(2021, 1, cf),
        CompositeInterval(2021, 2, cf),
        CompositeInterval(2021, 4, cf),
    ]
    vals = torch.tensor(
        [
            [[1000, 1000, 1000, -9999, -600]],
            [[9000, -9999, 1200, -9999, -9999]],
            [[-9999, 9000, 1400, -9999, -9999]],
            [[2500, 2500, 1600, -9999, -300]],
        ],
        dtype=torch.int16,
        device=dev,
    )
    doys = torch.tensor(
        [
            [[360, 360, 360, -32768, 360]],
            [[3, -32768, 3, -32768, -32768]],
            [[-32768, 10, 10, -32768, -32768]],
            [[24, 24, 24, -32768, 24]],
        ],
        dtype=torch.int16,
        device=dev,
    )
    qas = torch.tensor(
        [
            [[1, 2, 1, 255, 1]],
            [[2, 255, 1, 255, 255]],
            [[255, 2, 1, 255, 255]],
            [[1, 1, 1, 255, 1]],
        ],
        dtype=torch.uint8,
        device=dev,
    )

    vals_orig = vals.clone()
    doys_orig = doys.clone()

    gf_opt = linear_gap_fill(vals[:, :, :4], doys[:, :, :4], intvs, qa=qas[:, :, :4], nodata=-9999, is_thermal=False)
    assert torch.equal(vals, vals_orig) and torch.equal(doys, doys_orig)

    v_opt = gf_opt.values.cpu().numpy()[:, 0, :]
    q_opt = gf_opt.meta_qa.cpu().numpy()[:, 0, :]  # type: ignore[union-attr]
    d_opt = gf_opt.meta_doy.cpu().numpy()[:, 0, :]

    assert v_opt[1].tolist() == [1500, 1500, 1200, -9999]
    assert q_opt[1].tolist() == [33, 32, 1, 255]
    assert d_opt[1].tolist() == [-1, -1, 3, -32768]

    assert v_opt[2].tolist() == [1800, 9000, 1400, -9999]
    assert q_opt[2].tolist() == [31, 2, 1, 255]
    assert d_opt[2].tolist() == [-1, 10, 10, -32768]

    gf_tir = linear_gap_fill(vals[:, :, 4:], doys[:, :, 4:], intvs, qa=qas[:, :, 4:], nodata=-9999, is_thermal=True)
    assert gf_tir.values.cpu().numpy()[:, 0, 0].tolist() == [-600, -500, -440, -300]
    assert gf_tir.meta_qa is not None and gf_tir.meta_qa.cpu().numpy()[:, 0, 0].tolist() == [1, 31, 31, 1]

    gf_s2 = linear_gap_fill(vals[:, :, :1], doys[:, :, :1], intvs, qa=None, nodata=-9999)
    assert gf_s2.meta_qa is None
    assert gf_s2.values.cpu().numpy()[:, 0, 0].tolist() == [1000, 9000, 6833, 2500]

    # Exact int64 linear interpolation regression: CPU == MPS == CUDA on half-way case (1000 + 9/14 * 4795 = 4082.5 -> 4082, Wait: 9*4795=43155, 43155/14=3082.5 -> 4082.5 -> banker's round 4082? Let's verify 1000 + 3082.5 = 4082.5 -> 4082!)
    # Check exact CPU == dev parity across range=14, delt=9, pre=1000, nxt=5795 (which previously diverged on MPS float32!)
    intvs_3 = [CompositeInterval(2022, 1, cf), CompositeInterval(2022, 2, cf), CompositeInterval(2022, 3, cf)]
    v3 = torch.tensor([[[1000]], [[-9999]], [[5795]]], dtype=torch.int16)
    d3 = torch.tensor([[[1]], [[-32768]], [[15]]], dtype=torch.int16)
    gf_cpu = linear_gap_fill(v3, d3, intvs_3, nodata=-9999, device="cpu")
    gf_dev = linear_gap_fill(v3.to(dev), d3.to(dev), intvs_3, nodata=-9999, device=dev)
    assert torch.equal(gf_cpu.values, gf_dev.values.cpu())

    # Float [0, 1] inputs must NOT be rounded to integers!
    vf = torch.tensor([[[0.1]], [[-9999.0]], [[0.5]]], dtype=torch.float32, device=dev)
    df = torch.tensor([[[2]], [[-32768]], [[18]]], dtype=torch.int16, device=dev)
    gf_f = linear_gap_fill(vf, df, intvs_3, nodata=-9999.0, min_valid=0.0, max_valid=1.0, device=dev)
    assert abs(float(gf_f.values[1, 0, 0].cpu().item()) - 0.3) < 1e-5

    # CF_1_Day cross-year leap/non-leap shifting: 2021.365 + 1 == 2022.001 (NOT nonexistent 2021.366!)
    cf_1d = CompositeFrequency.CF_1_Day
    assert shift_interval(CompositeInterval(2021, 365, cf_1d), 1) == CompositeInterval(2022, 1, cf_1d)
    assert shift_interval(CompositeInterval(2022, 1, cf_1d), -1) == CompositeInterval(2021, 365, cf_1d)
    assert shift_interval(CompositeInterval(2020, 365, cf_1d), 1) == CompositeInterval(2020, 366, cf_1d)
    assert parse_interval_spec("2022", cf_1d, is_end=True) == CompositeInterval(2022, 365, cf_1d)
    assert parse_interval_spec("2024", cf_1d, is_end=True) == CompositeInterval(2024, 366, cf_1d)
    with pytest.raises(ValueError, match="float"):
        parse_interval_spec(2022.1, cf, is_end=False)  # type: ignore[arg-type]

    # Empty T=0 handled cleanly
    gf_empty = linear_gap_fill(
        torch.empty((0, 2, 2), dtype=torch.int16, device=dev),
        torch.empty((0, 2, 2), dtype=torch.int16, device=dev),
        [],
        nodata=-9999,
    )
    assert gf_empty.values.shape == (0, 2, 2)


@pytest.mark.parametrize("dev_str", _available_devices())
@pytest.mark.parametrize("compile_mode", [None, "default"])
def test_all_12_vis_oracle_parity_and_exact_dn(dev_str: str, compile_mode: str | None):
    pixels = [
        dict(blue=300, green=600, red=400, re1=900, re2=3200, re3=4600, nir=5000, swir1=1800, swir2=900),
        dict(blue=900, green=1100, red=700, re1=500, re2=400, re3=350, nir=300, swir1=200, swir2=150),
        dict(blue=1200, green=1800, red=2400, re1=2600, re2=2900, re3=3100, nir=3300, swir1=4200, swir2=3600),
        dict(blue=0, green=0, red=0, re1=0, re2=0, re3=0, nir=0, swir1=0, swir2=0),
        dict(blue=9000, green=100, red=200, re1=100, re2=8000, re3=9000, nir=5000, swir1=100, swir2=100),
        dict(blue=-9999, green=500, red=500, re1=500, re2=500, re3=500, nir=500, swir1=500, swir2=500),
    ]

    hls_bands = {
        "Blue": np.array([[p["blue"] for p in pixels]], dtype=np.int16),
        "Green": np.array([[p["green"] for p in pixels]], dtype=np.int16),
        "Red": np.array([[p["red"] for p in pixels]], dtype=np.int16),
        "RedEdge1": np.array([[p["re1"] for p in pixels]], dtype=np.int16),
        "RedEdge2": np.array([[p["re2"] for p in pixels]], dtype=np.int16),
        "RedEdge3": np.array([[p["re3"] for p in pixels]], dtype=np.int16),
        "Nir": np.full((1, len(pixels)), 1111, dtype=np.int16),
        "Nnir": np.array([[p["nir"] for p in pixels]], dtype=np.int16),
        "Swir1": np.array([[p["swir1"] for p in pixels]], dtype=np.int16),
        "Swir2": np.array([[p["swir2"] for p in pixels]], dtype=np.int16),
    }

    vis_hls = compute_vis(
        hls_bands,
        ALL_VI_NAMES,
        nodata=(-9999, -32768),
        use_nnir=True,
        device=dev_str,
        compile_mode=compile_mode,
    )
    assert tuple(vis_hls.keys()) == ALL_VI_NAMES

    for idx, px in enumerate(pixels):
        oracle = _oracle_all_12_vis(px)
        for vname in ALL_VI_NAMES:
            got = int(vis_hls[vname].cpu().numpy()[0, idx])
            if idx == 5 and vname == "EVI":
                expected = const.Int16_NoData
            else:
                expected = const.Int16_NoData if oracle[vname] is None else int(oracle[vname])
            assert got == expected, f"[{dev_str}/{compile_mode}] HLS {vname} px {idx}: got {got}, oracle {expected}"

    # Exact DN-unit EVI & IRECI regressions (previously broken by 0.0001 binary rounding!)
    # 1) blue=1380, red=50, nir=50 -> exact EVI 0/0 -> MUST be -32768 (NOT 0!)
    # 2) blue=476, red=26, nir=4434 -> exact EVI == 1.0 -> MUST be 10000 (NOT falsely masked to -32768!)
    evi_edge = compute_vi(
        "EVI",
        {
            "Blue": np.array([[1380, 476]], dtype=np.int16),
            "Red": np.array([[50, 26]], dtype=np.int16),
            "Nnir": np.array([[50, 4434]], dtype=np.int16),
        },
        use_nnir=True,
        device=dev_str,
    ).cpu().numpy()[0]
    assert evi_edge.tolist() == [const.Int16_NoData, 10000]

    # Exact IRECI == 3.0 -> MUST be 30000 (NOT falsely masked to -32768!)
    # (re3 - red) / (re1 / re2) == 30000 when re3=6400, red=400, re1=1000, re2=5000 -> (6000 * 5000) / 1000 = 30000
    ireci_edge = compute_vi(
        "IRECI",
        {
            "Red": np.array([[400]], dtype=np.int16),
            "RedEdge1": np.array([[1000]], dtype=np.int16),
            "RedEdge2": np.array([[5000]], dtype=np.int16),
            "RedEdge3": np.array([[6400]], dtype=np.int16),
        },
        device=dev_str,
    ).cpu().numpy()[0]
    assert ireci_edge.tolist() == [30000]

    # S2 mode (use_nnir=False -> MUST use B08, NOT B8A!)
    s2_bands = {
        "B04": np.array([[400]], dtype=np.int16),
        "B08": np.array([[5000]], dtype=np.int16),
        "B8A": np.array([[1000]], dtype=np.int16),
    }
    ndvi_s2 = compute_vi("NDVI", s2_bands, use_nnir=False, device=dev_str)
    expected_ndvi = int(np.rint((5000 - 400) / (5000 + 400) * 10000))
    assert int(ndvi_s2.cpu().item()) == expected_ndvi


@pytest.mark.parametrize("dev_str", _available_devices())
@pytest.mark.parametrize("compile_mode", [None, "default"])
def test_all_54_metrics_oracle_mps_gather_and_clamping(dev_str: str, compile_mode: str | None):
    T, H, W = 9, 4, 3
    sr = np.full((T, H, W), -9999, dtype=np.int16)
    vi = np.full((T, H, W), const.Int16_NoData, dtype=np.int16)

    sr[:, 0, 0] = [1000, 1500, 2200, 3100, 4000, 3500, 2600, 1800, 1200]
    vi[:, 0, 0] = [2000, 3000, 5000, 7500, 8200, 7000, 4800, 3200, 2200]
    sr[:, 0, 1] = [0, -9999, 500, 1200, -9999, 1800, 900, -9999, 200]
    vi[:, 0, 1] = [1000, -32768, 2500, 6000, -32768, 7000, 4000, -32768, 1500]
    sr[:2, 0, 2] = [3000, 1000]
    vi[:2, 0, 2] = [2000, 8000]
    sr[3, 1, 0] = 2400
    vi[3, 1, 0] = 5500
    sr[:, 1, 1] = 10000
    vi[:, 1, 1] = 5000
    sr[:, 2, 0] = [-500, -300, -100, 100, 400, 900, 1500, 1800, 2000]
    vi[:, 2, 0] = [1000, 1200, 1500, 2000, 3000, 5000, 6500, 7000, 4000]
    sr[:5, 2, 1] = [1000, 2000, 3000, 4000, 5000]
    vi[2, 2, 1] = 6000
    sr[:, 2, 2] = [1000, 2000, -9999, 4000, 5000, -9999, -9999, -9999, -9999]
    vi[:5, 2, 2] = [1000, 2000, 3000, 4000, 5000]
    rng = np.random.default_rng(12345)
    sr[:, 3, :] = rng.integers(200, 5000, size=(T, W), dtype=np.int16)
    vi[:, 3, :] = rng.integers(-2000, 9000, size=(T, W), dtype=np.int16)

    m_full, names = compute_all_metrics(
        sr, vi, band_invalid=(-9999, -32768), vi_invalid=(-32768,), vi_name="NDVI",
        device=dev_str, compile_mode=compile_mode,
    )
    m_chunk, names_c = compute_all_metrics(
        sr, vi, band_invalid=(-9999, -32768), vi_invalid=(-32768,), vi_name="NDVI",
        tile_chunk_rows=2, device=dev_str, compile_mode=compile_mode,
    )
    assert names == all_metric_names("NDVI") == names_c
    assert m_full.shape == (54, H, W) and m_full.dtype == torch.int16
    assert torch.equal(m_full.cpu(), m_chunk.cpu())

    m_batch, b_names = compute_metrics_for_bands(
        {"Red": sr}, vi, band_invalid=(-9999, -32768), vi_invalid=(-32768,), vi_name="NDVI",
        tile_chunk_rows=2, device=dev_str, compile_mode=compile_mode,
    )
    assert b_names == names
    assert torch.equal(m_batch["Red"], m_full.cpu())

    arr_m = m_full.cpu().numpy()
    name_to_idx = {n: i for i, n in enumerate(names)}
    for r in range(H):
        for c in range(W):
            sr_f = np.where(sr[:, r, c] == -9999, np.nan, sr[:, r, c].astype(np.float64))
            vi_f = np.where(vi[:, r, c] == const.Int16_NoData, np.nan, vi[:, r, c].astype(np.float64))
            exp_self = _oracle_27_metrics_1d(sr_f, rank_vals=None)
            exp_vi = _oracle_27_metrics_1d(sr_f, rank_vals=vi_f)

            for sk in SELF_METRIC_NAMES:
                got_s = int(arr_m[name_to_idx[sk], r, c])
                got_v = int(arr_m[name_to_idx[f"{sk}.NDVI"], r, c])
                assert got_s == exp_self[sk], f"[{dev_str}] Self {sk} ({r},{c}): got {got_s}, oracle {exp_self[sk]}"
                assert got_v == exp_vi[sk], f"[{dev_str}] VI {sk}.NDVI ({r},{c}): got {got_v}, oracle {exp_vi[sk]}"

    # Regression 1: Apple MPS int64 gather truncation on large int16 values (> 4096)
    hi_sr = np.empty((100, 1, 4), dtype=np.int16)
    hi_sr[:, 0, 0] = 9997
    hi_sr[:, 0, 1] = 29997
    hi_sr[0, 0, 1] = 500
    hi_sr[:, 0, 2] = rng.integers(4500, 10000, size=100, dtype=np.int16)
    hi_sr[:, 0, 3] = rng.integers(0, 10000, size=100, dtype=np.int16)
    hi_cpu, _ = compute_self_metrics(hi_sr, invalid_values=(-9999, -32768), device="cpu")
    hi_dev, _ = compute_self_metrics(hi_sr, invalid_values=(-9999, -32768), device=dev_str)
    assert torch.equal(hi_cpu, hi_dev.cpu()), f"[{dev_str}] MPS/GPU int64 precision mismatch vs CPU!"

    # Regression 2: IRECI [-30000, +30000] amplitude/std MUST clamp to +32767 (never wrap int16!)
    ireci_ts = np.array([[[-20000]], [[-20000]], [[20000]], [[20000]]], dtype=np.int16)
    m_ireci, i_names = compute_self_metrics(ireci_ts, invalid_values=(-32768,), device=dev_str)
    i_idx = {n: k for k, n in enumerate(i_names)}
    assert int(m_ireci[i_idx["ampsmaxsmin"], 0, 0].cpu().item()) == 32767
    assert int(m_ireci[i_idx["std2575"], 0, 0].cpu().item()) == 23094  # std([-20000, 20000], ddof=1) = 28284; 4 pts [-20k,-20k,20k,20k] -> std=23094
    ireci_2 = np.array([[[-30000]], [[30000]]], dtype=np.int16)
    m_ireci2, _ = compute_self_metrics(ireci_2, invalid_values=(-32768,), device=dev_str)
    assert int(m_ireci2[i_idx["std2575"], 0, 0].cpu().item()) == 32767  # true std = 42426 -> clamped to 32767!

    # Floating-point fallback matches exact int path
    m_fp, _ = compute_self_metrics(
        sr.astype(np.float32), invalid_values=(-9999.0, -32768.0), device=dev_str
    )
    assert torch.equal(m_fp.cpu(), m_full[:27].cpu())


def _build_synthetic_hls_raw(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "hls_raw"
    shp_path = _write_poly_shp(tmp_path / "shp" / "N40W100.shp", -100.006, 40.000, -100.000, 40.006)
    csv_path = tmp_path / "deg_join.csv"
    csv_path.write_text("utm_tile,deg_tile\n14TML,N40W100\n14TNL,N40W100\n", encoding="utf-8")

    geos_u = (413500.0, 50.0, 0.0, 4429500.0, 0.0, -50.0)
    U_H, U_W = 40, 40

    def write_raw_granule(sensor: str, tile: str, year: int, doy: int, vals: dict[str, int], fmask_val: int):
        subpath = Path(sensor) / str(year) / tile[:2] / tile[2] / tile[3] / tile[4]
        gran = f"HLS.{sensor}.T{tile}.{year}{doy:03d}T170000.v2.0"
        gdir = raw_dir / subpath / gran
        _write_tif(gdir / f"{gran}.Fmask.tif", np.full((U_H, U_W), fmask_val, dtype=np.uint8),
                   gdal_dtype=gdal.GDT_Byte, nodata=255, geos=geos_u, epsg=32614)
        b_list = const.HLS_L30_ALL_BANDS if sensor == "L30" else const.HLS_S30_ALL_BANDS
        for b in b_list:
            v = vals.get(b, 1000)
            _write_tif(gdir / f"{gran}.{b}.tif", np.full((U_H, U_W), v, dtype=np.int16),
                       gdal_dtype=gdal.GDT_Int16, nodata=-9999, geos=geos_u, epsg=32614)

    write_raw_granule("L30", "14TML", 2021, 360,
                      {"B02": 500, "B03": 800, "B04": 1000, "B05": 2000, "B06": 1500, "B07": 900, "B10": -500, "B11": -400},
                      fmask_val=64)
    write_raw_granule("S30", "14TNL", 2021, 360,
                      {"B02": 500, "B03": 800, "B04": 8500, "B05": 1200, "B06": 3200, "B07": 4600, "B08": 2000, "B8A": 8500, "B11": 1500, "B12": 900},
                      fmask_val=192)
    for jan_doy, red_v in [(1, 8800), (3, 9000), (5, 9200)]:
        write_raw_granule("S30", "14TML", 2022, jan_doy,
                          {"B02": 600, "B03": 900, "B04": red_v, "B05": 1100, "B06": 3000, "B07": 4200, "B08": 3500, "B8A": 3500, "B11": 1600, "B12": 900},
                          fmask_val=192)
    write_raw_granule("L30", "14TML", 2022, 10,
                      {"B02": 9000, "B03": 9000, "B04": 9000, "B05": 9000, "B06": 9000, "B07": 9000, "B10": 100, "B11": 100},
                      fmask_val=2)
    write_raw_granule("S30", "14TML", 2022, 25,
                      {"B02": 500, "B03": 1000, "B04": 2000, "B05": 1000, "B06": 3000, "B07": 5000, "B08": 5000, "B8A": 5000, "B11": 2000, "B12": 1000},
                      fmask_val=64)
    write_raw_granule("L30", "14TML", 2022, 32,
                      {"B02": 500, "B03": 900, "B04": 1500, "B05": 6000, "B06": 1800, "B07": 900, "B10": -300, "B11": -200},
                      fmask_val=64)

    return raw_dir, shp_path, csv_path


def test_fused_hls_pipeline_end_to_end_cpu_gpu_yaml_cli(tmp_path: Path):
    import pystac
    from rio_cogeo.cogeo import cog_validate

    raw_dir, shp_path, csv_path = _build_synthetic_hls_raw(tmp_path)
    # UTF-8 BOM CSV regression
    bom_csv = tmp_path / "deg_join_bom.csv"
    bom_csv.write_text("\ufeffutm_tile,deg_tile\n14TML,N40W100\n14TNL,N40W100\n", encoding="utf-8")
    assert read_utm_tiles_from_csv(bom_csv, "N40W100") == ["14TML", "14TNL"]
    # Invalid HLS band must fail loudly instead of emitting 100% NoData
    with pytest.raises(ValueError, match="Unsupported HLS band"):
        run_hls_pipeline("N40W100", "2021.52", "2022.05", indir=raw_dir, outdir=tmp_path / "bad_band", bands=["B04"])

    bands_hls = ["Blue", "Green", "Red", "RedEdge1", "RedEdge2", "RedEdge3", "Nnir", "Swir1", "Swir2", "Tir1"]

    results_by_dev = {}
    for dev_str in _available_devices():
        out_dir = tmp_path / f"hls_out_{dev_str}"
        res = run_hls_pipeline(
            deg_tile="N40W100",
            start="2021.52",
            end="2022.05",
            indir=raw_dir,
            outdir=out_dir,
            tile_join_csv=csv_path,
            ref_shp=shp_path,
            frequency="1w",
            resolution=0.001,
            bands=bands_hls,
            vi_list=ALL_VI_NAMES,
            vi_rank_band="NDVI",
            metrics_bands=["Red", "Nnir", "NDVI"],
            device=dev_str,
            compile_mode="default" if dev_str == "cuda" else None,
            cache_dir=tmp_path / "lut_cache",
            tile_chunk_rows=3,
            validate_cog=True,
        )
        results_by_dev[dev_str] = res

        assert [i.to_string() for i in res.processed_intervals] == [
            "2021.52", "2022.01", "2022.02", "2022.04", "2022.05",
        ]
        assert res.dst_grid.shape == (6, 6)

        with rasterio.open(res.composite_cogs["2021.52"]["sr"]) as ds:
            assert ds.compression.name.upper() == "ZSTD"
            assert ds.nodata == -9999
            b_idx = {d: i + 1 for i, d in enumerate(ds.descriptions)}
            assert np.all(ds.read(b_idx["Red"]) == 1000)
            assert np.all(ds.read(b_idx["Tir1"]) == -500)

        with rasterio.open(res.composite_cogs["2022.01"]["sr"]) as ds_sr, \
             rasterio.open(res.composite_cogs["2022.01"]["meta_qa"]) as ds_qa:
            b_idx = {d: i + 1 for i, d in enumerate(ds_sr.descriptions)}
            q_idx = {d: i + 1 for i, d in enumerate(ds_qa.descriptions)}
            assert np.all(ds_sr.read(b_idx["Red"]) == 1300)
            assert np.all(ds_qa.read(q_idx["MetaQa-Red"]) == 33)

        with rasterio.open(res.composite_cogs["2022.02"]["sr"]) as ds_sr, \
             rasterio.open(res.composite_cogs["2022.02"]["meta_qa"]) as ds_qa, \
             rasterio.open(res.composite_cogs["2022.02"]["meta_doy"]) as ds_doy, \
             rasterio.open(res.composite_cogs["2022.02"]["obs"]) as ds_obs:
            b_idx = {d: i + 1 for i, d in enumerate(ds_sr.descriptions)}
            q_idx = {d: i + 1 for i, d in enumerate(ds_qa.descriptions)}
            d_idx = {d: i + 1 for i, d in enumerate(ds_doy.descriptions)}
            assert np.all(ds_sr.read(b_idx["Red"]) == 1500)
            assert np.all(ds_qa.read(q_idx["MetaQa-Red"]) == 31)
            assert np.all(ds_doy.read(d_idx["MetaDoy-Red"]) == -1)
            assert ds_obs.nodata == 255
            assert np.all(ds_obs.read(1) == 1)
            assert np.all(ds_obs.read(2) == 0)

        px_04 = dict(blue=500, green=1000, red=2000, re1=1000, re2=3000, re3=5000, nir=5000, swir1=2000, swir2=1000)
        oracle_04 = _oracle_all_12_vis(px_04)
        with rasterio.open(res.composite_cogs["2022.04"]["vi"]) as ds_vi:
            assert ds_vi.nodata == const.Int16_NoData
            v_idx = {d: i + 1 for i, d in enumerate(ds_vi.descriptions)}
            for vname in ALL_VI_NAMES:
                expected = const.Int16_NoData if oracle_04[vname] is None else int(oracle_04[vname])
                assert int(ds_vi.read(v_idx[vname])[3, 3]) == expected

        red_ts, ndvi_ts = [], []
        for intv_s in ["2021.52", "2022.01", "2022.02", "2022.04", "2022.05"]:
            with rasterio.open(res.composite_cogs[intv_s]["sr"]) as ds:
                red_ts.append(int(ds.read(ds.descriptions.index("Red") + 1)[3, 3]))
            with rasterio.open(res.composite_cogs[intv_s]["vi"]) as ds:
                ndvi_ts.append(int(ds.read(ds.descriptions.index("NDVI") + 1)[3, 3]))

        exp_self = _oracle_27_metrics_1d(np.array(red_ts, dtype=np.float64))
        exp_vi = _oracle_27_metrics_1d(np.array(red_ts, dtype=np.float64), rank_vals=np.array(ndvi_ts, dtype=np.float64))
        with rasterio.open(res.metric_cogs["Red"]) as ds_m:
            assert ds_m.count == 54 and ds_m.nodata == const.Int16_NoData
            m_idx = {d: i + 1 for i, d in enumerate(ds_m.descriptions)}
            for sk in SELF_METRIC_NAMES:
                assert int(ds_m.read(m_idx[sk])[3, 3]) == exp_self[sk]
                assert int(ds_m.read(m_idx[f"{sk}.NDVI"])[3, 3]) == exp_vi[sk]

        all_cogs = [
            p for amap in res.composite_cogs.values() for p in amap.values()
        ] + list(res.metric_cogs.values())
        for cog_p in all_cogs:
            is_valid, errs, _ = cog_validate(str(cog_p))
            assert is_valid, f"COG validation failed for {cog_p}: {errs}"

        assert res.stac_catalog is not None and res.stac_catalog.is_file()
        cat = pystac.Catalog.from_file(str(res.stac_catalog))
        items = list(cat.get_items(recursive=True))
        assert len(items) == 6
        for it in items:
            assert "start_datetime" in it.properties and "end_datetime" in it.properties
            for asset in it.assets.values():
                assert not Path(asset.href).is_absolute()
                assert Path(asset.get_absolute_href()).is_file()

    # Exact bit-for-bit parity between CPU and every accelerator (CUDA or MPS)!
    res_cpu = results_by_dev["cpu"]
    for dev_str, res_dev in results_by_dev.items():
        if dev_str == "cpu":
            continue
        for intv_s in res_cpu.composite_cogs:
            for key in res_cpu.composite_cogs[intv_s]:
                with rasterio.open(res_cpu.composite_cogs[intv_s][key]) as dc, \
                     rasterio.open(res_dev.composite_cogs[intv_s][key]) as dg:
                    assert np.array_equal(dc.read(), dg.read()), f"CPU vs {dev_str} mismatch in {intv_s}/{key}"
        for bname in res_cpu.metric_cogs:
            with rasterio.open(res_cpu.metric_cogs[bname]) as dc, \
                 rasterio.open(res_dev.metric_cogs[bname]) as dg:
                assert np.array_equal(dc.read(), dg.read()), f"CPU vs {dev_str} mismatch in metrics/{bname}"

    yaml_cfg = tmp_path / "run_hls.yaml"
    yaml_cfg.write_text(
        "\n".join([
            "deg_tile: N40W100",
            'start: "2021.52"',
            'end: "2022.05"',
            f"indir: {raw_dir}",
            f"outdir: {tmp_path / 'yaml_out'}",
            f"tile_join_csv: {csv_path}",
            f"ref_shp: {shp_path}",
            "frequency: 1w",
            "resolution: 0.001",
            "bands: [Blue, Green, Red, Nnir, Swir1, Swir2, Tir1]",
            "vi_list: [NDVI, NDWI, EVI]",
            "metrics_bands: [Red, NDVI]",
            "write_metrics: false",
            "device: cpu",
        ]),
        encoding="utf-8",
    )
    res_yaml = run_hls_from_yaml(yaml_cfg, write_metrics=True, cache_dir=tmp_path / "lut_cache")
    with rasterio.open(res_yaml.metric_cogs["Red"]) as dy, \
         rasterio.open(results_by_dev["cpu"].metric_cogs["Red"]) as dc:
        assert np.array_equal(dy.read(), dc.read())

    # CLI two-way boolean override: YAML has write_metrics: false -> CLI --write_metrics turns it ON!
    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "script/hls/run_hls_ard.py",
            "--config", str(yaml_cfg),
            "--write_metrics",
            "--outdir", str(cli_out),
            "--cache_dir", str(tmp_path / "lut_cache"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (cli_out / "stac" / "catalog.json").is_file()
    assert list((cli_out / "metrics").rglob("*.metrics.tif"))


def test_fused_hls_pipeline_scientific_oracle_e2e(tmp_path: Path):
    raw_dir, shp_path, csv_path = _build_synthetic_hls_raw(tmp_path)
    bands_hls = ["Blue", "Green", "Red", "RedEdge1", "RedEdge2", "RedEdge3", "Nnir", "Swir1", "Swir2", "Tir1"]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = run_hls_pipeline(
        deg_tile="N40W100",
        start="2021.52",
        end="2022.05",
        indir=raw_dir,
        outdir=tmp_path / "fused_oracle",
        tile_join_csv=csv_path,
        ref_shp=shp_path,
        frequency="1w",
        resolution=0.001,
        bands=bands_hls,
        vi_list=ALL_VI_NAMES,
        vi_rank_band="NDVI",
        metrics_bands=["Red", "Nnir", "NDVI"],
        device=dev,
        write_stac=False,
        cache_dir=tmp_path / "lut_cache_oracle",
    )

    intv_order = ["2021.52", "2022.01", "2022.02", "2022.04", "2022.05"]
    assert list(res.composite_cogs.keys()) == intv_order

    from awards.compute.vi import VI_REQUIRED_ROLES

    role_map = {
        "blue": "Blue", "green": "Green", "red": "Red",
        "re1": "RedEdge1", "re2": "RedEdge2", "re3": "RedEdge3",
        "nir": "Nnir", "swir1": "Swir1", "swir2": "Swir2",
    }
    ts_red, ts_nnir, ts_ndvi = [], [], []
    sr_nodata = -9999
    for intv_s in intv_order:
        with rasterio.open(res.composite_cogs[intv_s]["sr"]) as ds_sr, \
             rasterio.open(res.composite_cogs[intv_s]["meta_qa"]) as ds_qa, \
             rasterio.open(res.composite_cogs[intv_s]["meta_doy"]) as ds_doy, \
             rasterio.open(res.composite_cogs[intv_s]["vi"]) as ds_vi:
            sr_nodata = int(ds_sr.nodata)
            sr_map = {d: ds_sr.read(i + 1) for i, d in enumerate(ds_sr.descriptions)}
            qa_map = {d: ds_qa.read(i + 1) for i, d in enumerate(ds_qa.descriptions)}
            doy_map = {d: ds_doy.read(i + 1) for i, d in enumerate(ds_doy.descriptions)}
            vi_map = {d: ds_vi.read(i + 1) for i, d in enumerate(ds_vi.descriptions)}

            ts_red.append(sr_map["Red"])
            ts_nnir.append(sr_map["Nnir"])
            ts_ndvi.append(vi_map["NDVI"])

            assert np.any(sr_map["Red"] != sr_nodata)
            assert np.any(qa_map["MetaQa-Red"] != const.UInt8_NoData)
            assert np.any(doy_map["MetaDoy-Red"] != const.Int16_NoData)

            H, W = sr_map["Red"].shape
            for r in range(H):
                for c in range(W):
                    px = {role: int(sr_map[bname][r, c]) for role, bname in role_map.items()}
                    px_f = {k: (0.0 if v == sr_nodata else float(v)) for k, v in px.items()}
                    oracle_vi = _oracle_all_12_vis(px_f)
                    for vname in ALL_VI_NAMES:
                        got = int(vi_map[vname][r, c])
                        req = VI_REQUIRED_ROLES[vname]
                        if any(px[role] == sr_nodata or px[role] <= 0 for role in req):
                            assert got == const.Int16_NoData, f"{intv_s} {vname} ({r},{c}) expected NoData, got {got}"
                        else:
                            exp = oracle_vi[vname]
                            if exp is None:
                                assert got == const.Int16_NoData, f"{intv_s} {vname} ({r},{c}) expected NoData, got {got}"
                            else:
                                assert abs(got - exp) <= 1, f"{intv_s} {vname} ({r},{c}): got {got}, oracle {exp}"

    # Verify all 54 metrics for Red & Nnir and 27 self-metrics for NDVI against independent 1D oracle
    red_cube = np.stack(ts_red, axis=0)
    nnir_cube = np.stack(ts_nnir, axis=0)
    ndvi_cube = np.stack(ts_ndvi, axis=0)
    H, W = red_cube.shape[1:]
    for bname, cube in (("Red", red_cube), ("Nnir", nnir_cube)):
        with rasterio.open(res.metric_cogs[bname]) as ds_m:
            m_map = {d: ds_m.read(i + 1) for i, d in enumerate(ds_m.descriptions)}
        for r in range(H):
            for c in range(W):
                v = cube[:, r, c].astype(np.float64)
                v[cube[:, r, c] == sr_nodata] = np.nan
                rk = ndvi_cube[:, r, c].astype(np.float64)
                rk[ndvi_cube[:, r, c] == const.Int16_NoData] = np.nan
                o_self = _oracle_27_metrics_1d(v, None, nodata=const.Int16_NoData)
                o_vi = _oracle_27_metrics_1d(v, rk, nodata=const.Int16_NoData)
                for k, exp in o_self.items():
                    assert abs(int(m_map[k][r, c]) - exp) <= 1, f"{bname}.{k} ({r},{c}): {m_map[k][r, c]} vs {exp}"
                for k, exp in o_vi.items():
                    assert abs(int(m_map[f"{k}.NDVI"][r, c]) - exp) <= 1, f"{bname}.{k}.NDVI ({r},{c}): {m_map[f'{k}.NDVI'][r, c]} vs {exp}"


def test_compute_and_hls_pipeline_regressions(tmp_path: Path):
    import logging
    from datetime import datetime, timezone

    from rasterio.transform import from_origin

    from awards.common.intervals import CompositeFrequency, CompositeInterval
    from awards.compute.deg_tile import deg_tile_overlap_obs
    from awards.compute.hls_preprocess import is_hls_thermal_band
    from awards.compute.vi import valid_band_mask
    from awards.io.cog_writer import write_cog
    from awards.io.stac_discovery import SceneRecord
    from awards.pipelines.common import compute_vi_cubes

    devices = _available_devices()

    # hls_preprocess: Sensor enum, uint16, MPS device precedence
    assert is_hls_thermal_band("B10", sensor=const.Sensor.L30) is True
    assert is_hls_thermal_band("B10", sensor=const.Sensor.S30) is False
    for dev in devices:
        cld, _ = decode_hls_fmask(np.array([[0, 2, 32, 255]], dtype=np.uint16), device=dev)
        assert cld.cpu().tolist() == [[0, 1, 0, 255]]
        masked = mask_hls_band(np.array([[100, 200, 300, 400]], dtype=np.uint16), cld, nodata=0)
        assert masked.dtype == torch.uint16 and masked.cpu().tolist() == [[100, 0, 300, 0]]
        if dev != "cpu":
            band_dev = torch.tensor([[100, 200]], dtype=torch.int16, device=dev)
            out_dev = mask_hls_band(band_dev, np.array([[0, 1]], dtype=np.uint8))
            assert out_dev.device.type == dev.split(":")[0]

    # composite: exact 1D medoid without float midpoint drift + extreme floats + int32 > 2^24 + uint16
    rng = np.random.default_rng(123)
    arr_f32 = rng.normal(size=(4, 50, 50)).astype(np.float32)
    ext_f32 = torch.tensor([[[-3e38]], [[3e38]]], dtype=torch.float32)
    big_i32 = torch.tensor([[[16777216]], [[16777217]], [[16777218]]], dtype=torch.int32)
    u16_stack = torch.from_numpy(np.array([[[10, 0]], [[30, 0]], [[20, 0]]], dtype=np.uint16))
    for dev in devices:
        res_f = medoid_composite(torch.from_numpy(arr_f32).to(dev), nodata=float("nan"))
        idx_np = res_f.meta_idx.cpu().numpy()
        for r in range(0, 50, 5):
            for c in range(0, 50, 5):
                col = arr_f32[:, r, c]
                s = np.sort(col)
                expected = min(i for i in range(4) if col[i] == s[1] or col[i] == s[2])
                assert int(idx_np[r, c]) == expected
        r_ext = medoid_composite(ext_f32.to(dev), nodata=float("nan"))
        assert r_ext.meta_idx.item() == 0 and r_ext.value.item() == ext_f32[0, 0, 0].item()
        r_big = medoid_composite(big_i32.to(dev), nodata=-9999)
        assert r_big.meta_idx.item() == 1 and r_big.value.item() == 16777217
        r_u16 = medoid_composite(u16_stack.to(dev), nodata=0)
        assert r_u16.value.dtype == torch.uint16 and r_u16.value.cpu().tolist() == [[20, 0]]

    # deg_tile_overlap_obs: negative int16 & uint16
    lut_id = torch.tensor([[0, 1]], dtype=torch.int64)
    for dev in devices:
        r_neg = deg_tile_overlap_obs(
            [torch.tensor([[-50, -9999]], dtype=torch.int16, device=dev), torch.tensor([[-10, -20]], dtype=torch.int16, device=dev)],
            [lut_id.to(dev), lut_id.to(dev)],
            nodata=-9999,
        )
        assert r_neg.cpu().tolist() == [[-10, -20]]

    # gap_fill: float64 MPS, uint16, is_thermal=True + nodata=NaN
    intvs = [CompositeInterval(2024, i, CompositeFrequency.CF_10_Day) for i in (1, 2, 3)]
    doys = torch.tensor([[[5]], [[0]], [[25]]], dtype=torch.int16)
    vals_f64 = torch.tensor([[[-10.0]], [[float("nan")]], [[-2.0]]], dtype=torch.float64)
    vals_u16 = torch.from_numpy(np.array([[[100]], [[0]], [[300]]], dtype=np.uint16))
    for dev in devices:
        gf_th = linear_gap_fill(vals_f64, doys, intvs, nodata=float("nan"), is_thermal=True, device=dev)
        assert float(gf_th.values[0, 0, 0].item()) == -10.0 and np.isfinite(float(gf_th.values[1, 0, 0].item()))
        gf_u = linear_gap_fill(vals_u16, doys, intvs, nodata=0, device=dev)
        assert gf_u.values.dtype == torch.uint16 and 100 < int(gf_u.values[1, 0, 0].item()) < 300

    # vi: exact int64 IRECI boundary & half-to-even parity across CPU/MPS/CUDA + int32 non-aliasing
    bands_ireci = {
        "RED": torch.tensor([[0, 0, 0]], dtype=torch.int16),
        "REDEDGE1": torch.tensor([[29999, 29999, 29999]], dtype=torch.int16),
        "REDEDGE2": torch.tensor([[30000, 30000, 30001]], dtype=torch.int16),
        "REDEDGE3": torch.tensor([[29999, 30000, 29999]], dtype=torch.int16),
    }
    ref_ireci = compute_vi("IRECI", bands_ireci, device="cpu")
    assert ref_ireci.tolist() == [[30000, -32768, -32768]]
    for dev in devices:
        assert torch.equal(compute_vi("IRECI", bands_ireci, device=dev).cpu(), ref_ireci)
        vm = valid_band_mask((torch.tensor([[16777216, 16777217]], dtype=torch.int32, device=dev),), invalid_vals=(16777216,))
        assert vm.cpu().tolist() == [[False, True]]

    # metrics: uint16, float64 MPS, 2D shape mismatch, out_nodata=32767 clamping
    for dev in devices:
        big_vi = torch.tensor([[[40000.0]], [[40000.0]], [[40000.0]]], dtype=torch.float64)
        m_hi, _ = compute_self_metrics(big_vi, invalid_values=(float("nan"),), out_nodata=32767, device=dev)
        assert int(m_hi[0, 0, 0].item()) == 32766
        m_u16, _ = compute_all_metrics(
            torch.from_numpy(np.array([[[100, 0]], [[200, 0]], [[300, 0]]], dtype=np.uint16)),
            torch.tensor([[[1000.0, float("nan")]], [[2000.0, float("nan")]], [[3000.0, float("nan")]]], dtype=torch.float64),
            band_invalid=(0,), vi_invalid=(float("nan"),), device=dev,
        )
        assert m_u16.shape == (54, 1, 2)
        with pytest.raises(ValueError, match="vi_stack has shape"):
            compute_all_metrics(torch.zeros((3, 4), dtype=torch.int16), torch.zeros((4, 3), dtype=torch.int16), device=dev)

    # common.py deduplicated VI warnings + hls.py T-prefix tile + overwrite=False early exit & 0-byte regen
    msgs: list[str] = []

    class CaptureHandler(logging.Handler):
        def emit(self, record):
            msgs.append(record.getMessage())

    handler = CaptureHandler()
    common_log = logging.getLogger("awards.pipelines.common")
    common_log.addHandler(handler)
    try:
        compute_vi_cubes(
            {"Red": torch.full((3, 8, 8), 1000, dtype=torch.int16), "Nnir": torch.full((3, 8, 8), 3000, dtype=torch.int16)},
            ("Red", "Nnir"), ("NDVI", "EVI", "IRECI"),
            t_tgt=3, h_deg=8, w_deg=8, nodata=-9999, use_nnir=True, tile_chunk_rows=2,
            device=torch.device("cpu"), compile_mode=None,
        )
    finally:
        common_log.removeHandler(handler)
    assert len(msgs) == 2

    tf_30m = from_origin(500000.0, 4500000.0, 30.0, 30.0)
    hls_in = tmp_path / "hls_reg_in"
    fmask_p = write_cog(hls_in / "fm.tif", np.zeros((16, 16), dtype=np.uint8), transform=tf_30m, crs="EPSG:32614", nodata=255, blocksize=64)
    b04_p = write_cog(hls_in / "b04.tif", np.full((16, 16), 1000, dtype=np.int16), transform=tf_30m, crs="EPSG:32614", nodata=-9999, blocksize=64)
    b05_p = write_cog(hls_in / "b05.tif", np.full((16, 16), 3000, dtype=np.int16), transform=tf_30m, crs="EPSG:32614", nodata=-9999, blocksize=64)
    rec = SceneRecord(
        scene_id="HLS.L30.T14TNL.2024185T170000.v2.0", sensor="L30", tile="T14TNL",
        sensing_time=datetime(2024, 7, 3, 17, 0, tzinfo=timezone.utc),
        assets={"Fmask": str(fmask_p), "B04": str(b04_p), "B05": str(b05_p)},
    )
    hls_out = tmp_path / "hls_reg_out"
    r1 = run_hls_pipeline(
        "N40W099", "2024.27", "2024.27", scenes=[rec], utm_tiles=["14TNL"], outdir=hls_out,
        bounds=(-99.005, 40.640, -98.995, 40.650), resolution=0.002,
        bands=("Red", "Nnir"), vi_list=("NDVI",), write_stac=False, device="cpu", overwrite=True,
    )
    r2 = run_hls_pipeline(
        "N40W099", "2024.27", "2024.27", scenes=[rec], utm_tiles=["14TNL"], outdir=hls_out,
        bounds=(-99.005, 40.640, -98.995, 40.650), resolution=0.002,
        bands=("Red", "Nnir"), vi_list=("NDVI",), write_stac=False, device="cpu", overwrite=False,
    )
    assert "warp_lut" not in r2.timings_sec
    r1.metric_cogs["NDVI"].write_bytes(b"")
    run_hls_pipeline(
        "N40W099", "2024.27", "2024.27", scenes=[rec], utm_tiles=["14TNL"], outdir=hls_out,
        bounds=(-99.005, 40.640, -98.995, 40.650), resolution=0.002,
        bands=("Red", "Nnir"), vi_list=("NDVI",), write_stac=False, device="cpu", overwrite=False,
    )
    assert r1.metric_cogs["NDVI"].stat().st_size > 0
