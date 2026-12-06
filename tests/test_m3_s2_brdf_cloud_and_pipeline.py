from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from osgeo import gdal

from awards.common import const
from awards.compute import (
    ALL_VI_NAMES,
    S2_BRDF_PARAMS,
    SELF_METRIC_NAMES,
    S2AngleGrids5km,
    additional_cloud_mask,
    all_metric_names,
    apply_s2_brdf_from_5km,
    brdf_c_factor,
    build_cloud_masker,
    build_s2_mean_view_angles_5km,
    harmonize_s2_dn,
    interpolate_s2_angle_grid,
    needs_n0400_offset,
    parse_s2_angles_xml,
    resample_s2_band,
    scl_to_cloud_mask,
    union_cloud_masks,
)
from awards.pipelines import run_s2_from_yaml, run_s2_pipeline
from fixtures import (
    _build_full_s2_mtd_tl_xml,
    _oracle_27_metrics_1d,
    _oracle_all_12_vis,
    _oracle_brdf_nbar,
    _read_tif,
    _write_poly_shp,
    _write_raster,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


@pytest.mark.parametrize("dev_str", _available_devices())
def test_s2_n0400_detection_harmonization_and_resampling(dev_str: str, tmp_path: Path):
    assert needs_n0400_offset("S2A_MSIL2A_20220505T170000_N0400_R126_T14TNL_20220505T210000.SAFE")
    assert needs_n0400_offset("S2B_MSIL2A_20240701T170000_N0510_R126_T14TNL_20240701T210000.SAFE")
    assert not needs_n0400_offset("S2A_MSIL2A_20210701T170000_N0301_R126_T14TNL_20210701T210000.SAFE")
    assert needs_n0400_offset(sensing_time=datetime(2022, 1, 25, 12, 0, tzinfo=timezone.utc))
    assert not needs_n0400_offset(sensing_time=datetime(2022, 1, 24, 23, 59, tzinfo=timezone.utc))

    # Regression: explicit baseline "03.01" must NOT fall through to sensing_time >= 2022-01-25!
    assert not needs_n0400_offset(baseline="03.01", sensing_time=datetime(2022, 5, 1, tzinfo=timezone.utc))
    # Regression: reprocessed pre-2022 baseline "05.00" returns True
    assert needs_n0400_offset(baseline="05.00", sensing_time=datetime(2020, 6, 1, tzinfo=timezone.utc))
    # Regression: authoritative MTD_MSIL2A.xml <BOA_ADD_OFFSET>
    mtd_xml = tmp_path / "MTD_MSIL2A.xml"
    mtd_xml.write_text("<root><BOA_ADD_OFFSET>-1000</BOA_ADD_OFFSET></root>", encoding="utf-8")
    assert needs_n0400_offset(xml_path=mtd_xml)

    raw = np.array([[0, 1, 500, 1000, 1001, 6600]], dtype=np.uint16)

    signed = harmonize_s2_dn(raw, apply_offset=True, preserve_signed=True, device=dev_str)
    assert signed.dtype == torch.int16
    assert signed.cpu().numpy()[0].tolist() == [-32768, -999, -500, 0, 1, 5600]

    clamped = harmonize_s2_dn(raw, apply_offset=True, preserve_signed=False, out_nodata=0, device=dev_str)
    assert clamped.cpu().numpy()[0].tolist() == [0, 0, 0, 1, 1, 5600]

    pre = harmonize_s2_dn(raw, apply_offset=False, device=dev_str)
    assert pre.cpu().numpy()[0].tolist() == [-32768, 1, 500, 1000, 1001, 6600]

    r20 = torch.tensor([[100, 200], [300, 400]], dtype=torch.int16, device=dev_str)
    r10 = resample_s2_band(r20, (4, 4), mode="nearest")
    assert r10.shape == (4, 4) and r10.dtype == torch.int16
    assert r10.cpu().numpy().tolist() == [
        [100, 100, 200, 200],
        [100, 100, 200, 200],
        [300, 300, 400, 400],
        [300, 300, 400, 400],
    ]

    # Regression: bilinear & bicubic MUST mask NoData (-32768) so it never blends or wraps int16!
    edge_20 = torch.tensor([[9800, -32768], [9800, -32768]], dtype=torch.int16, device=dev_str)
    for mode in ("bilinear", "bicubic"):
        up = resample_s2_band(edge_20, (4, 4), mode=mode, nodata=-32768).cpu().numpy()
        valid_vals = up[up != -32768]
        assert valid_vals.size > 0
        assert np.all((valid_vals >= 9000) & (valid_vals <= 10500)), f"NoData bleed/wrap in {mode}: {up}"
        assert up[0, 3] == -32768


@pytest.mark.parametrize("dev_str", _available_devices())
def test_s2_circular_angle_interpolation_and_mean(dev_str: str):
    az_5km = np.empty((23, 23), dtype=np.float64)
    for c in range(23):
        az_5km[:, c] = (356.0 + (8.0 * c / 22.0)) % 360.0
    az_5km[0, 0] = np.nan
    az_5km[-1, -1] = np.nan

    full_up = interpolate_s2_angle_grid(az_5km, 64, 64, is_azimuth=True, device=dev_str)
    chunk_top = interpolate_s2_angle_grid(az_5km, 64, 64, is_azimuth=True, y0=0, y1=32, device=dev_str)
    chunk_bot = interpolate_s2_angle_grid(az_5km, 64, 64, is_azimuth=True, y0=32, y1=64, device=dev_str)
    tol = 1e-5 if dev_str == "mps" else 1e-12
    assert torch.allclose(full_up, torch.cat([chunk_top, chunk_bot], dim=0), atol=tol)

    arr_deg = full_up.cpu().numpy()
    dist_from_north = np.minimum(arr_deg, 360.0 - arr_deg)
    assert np.all(dist_from_north < 6.0), f"Seam artefact detected: max dist from North = {dist_from_north.max()}"

    # Circular mean view azimuth across [355, 5] must be 0.0 deg (NOT 180.0 deg!)
    grids = S2AngleGrids5km(
        sza=np.full((23, 23), 30.0),
        saa=np.full((23, 23), 150.0),
        vza={"B02": np.full((23, 23), 6.0), "B03": np.full((23, 23), 10.0)},
        vaa={"B02": np.full((23, 23), 355.0), "B03": np.full((23, 23), 5.0)},
    )
    mean_vza, mean_vaa = build_s2_mean_view_angles_5km(grids)
    assert np.allclose(mean_vza, 8.0, atol=1e-6)
    north_dist = np.minimum(mean_vaa, 360.0 - mean_vaa)
    assert np.all(north_dist < 1e-6)


@pytest.mark.parametrize("dev_str", _available_devices())
@pytest.mark.parametrize("compile_mode", [None, "default"])
def test_s2_brdf_oracle_physical_invariants_and_high_sza(dev_str: str, compile_mode: str | None, tmp_path: Path):
    dev = torch.device(dev_str)
    f_dt = torch.float32 if dev.type == "mps" else torch.float64

    for band, (f_iso, f_vol, f_geo) in S2_BRDF_PARAMS.items():
        # 1) Nadir invariant: vza = 0 => c-factor == 1.0
        c_nadir = brdf_c_factor(
            torch.full((1, 3), 35.0, dtype=f_dt, device=dev),
            torch.full((1, 3), 150.0, dtype=f_dt, device=dev),
            torch.zeros((1, 3), dtype=f_dt, device=dev),
            torch.full((1, 3), 42.0, dtype=f_dt, device=dev),
            f_iso, f_vol, f_geo,
        )
        assert torch.allclose(c_nadir, torch.ones_like(c_nadir), atol=1e-5)

        # 2) Azimuth-rotation invariance across 0/360 seam + match to independent Lucht/Roy oracle
        sza_v, vza_v, sr_v = 32.5, 9.4, 3456
        expected = _oracle_brdf_nbar(float(sr_v), sza_v, 140.0, vza_v, 100.0, band)
        c_az = brdf_c_factor(
            torch.full((1, 3), sza_v, dtype=f_dt, device=dev),
            torch.tensor([[140.0, 20.0, 355.0]], dtype=f_dt, device=dev),
            torch.full((1, 3), vza_v, dtype=f_dt, device=dev),
            torch.tensor([[100.0, 340.0, 315.0]], dtype=f_dt, device=dev),
            f_iso, f_vol, f_geo,
        )
        out_az = torch.round(sr_v * c_az).to(torch.int16).cpu().numpy()[0]
        assert len(set(out_az.tolist())) == 1, f"{band}: azimuth wrap broke invariance: {out_az}"
        assert abs(int(out_az[0]) - expected) <= 1, f"{band}: got {out_az[0]}, oracle {expected}"

        # 3) Hotspot backscatter (c < 1) vs Darkspot forward-scatter (c > 1)
        c_hd = brdf_c_factor(
            torch.tensor([[30.0, 30.0]], dtype=f_dt, device=dev),
            torch.tensor([[120.0, 120.0]], dtype=f_dt, device=dev),
            torch.tensor([[30.0, 30.0]], dtype=f_dt, device=dev),
            torch.tensor([[120.0, 300.0]], dtype=f_dt, device=dev),
            f_iso, f_vol, f_geo,
        ).cpu().numpy()[0]
        assert float(c_hd[0]) < 1.0 and float(c_hd[1]) > 1.0

        # 4) Regression: high-SZA pole (85.5..92 deg) returns NaN (masked to NoData in compute_nbar_int16, never explodes!)
        c_pole = brdf_c_factor(
            torch.tensor([[85.5, 87.5, 92.0]], dtype=f_dt, device=dev),
            torch.tensor([[120.0, 120.0, 120.0]], dtype=f_dt, device=dev),
            torch.tensor([[8.0, 8.0, 8.0]], dtype=f_dt, device=dev),
            torch.tensor([[100.0, 100.0, 100.0]], dtype=f_dt, device=dev),
            f_iso, f_vol, f_geo,
        ).cpu().numpy()[0]
        assert np.all(np.isnan(c_pole)), f"{band}: high-SZA pole should be NaN, got {c_pole}"

    # 5) Fused chunked 5 km -> target BRDF matches unchunked identically (and works on MPS!)
    xml_p = tmp_path / "MTD_TL.xml"
    _build_full_s2_mtd_tl_xml(xml_p, "14TNL", "20220505T170000", 32, 32, 413600.0, 4429600.0, 32614)
    grids = parse_s2_angles_xml(xml_p)
    sr_tile = torch.full((32, 32), 5600, dtype=torch.int16, device=dev)
    cld_tile = torch.zeros((32, 32), dtype=torch.uint8, device=dev)
    cld_tile[24:, :] = 1

    nbar_full = apply_s2_brdf_from_5km(sr_tile, "B08", grids, cloud_mask=cld_tile, tile_chunk_rows=32, device=dev)
    nbar_chunk = apply_s2_brdf_from_5km(
        sr_tile, "B08", grids, cloud_mask=cld_tile, tile_chunk_rows=8, device=dev, compile_mode=compile_mode
    )
    assert torch.equal(nbar_full.cpu(), nbar_chunk.cpu())
    exp_b08 = _oracle_brdf_nbar(5600.0, 30.0, 340.5, 8.0, 355.0, "B08")
    assert abs(int(nbar_full[5, 5].cpu().item()) - exp_b08) <= 1
    assert torch.all(nbar_full[24:, :] == const.Int16_NoData)


@pytest.mark.parametrize("dev_str", _available_devices())
def test_s2_cloud_maskers_scl_add_union_and_custom(dev_str: str):
    dev = torch.device(dev_str)

    scl = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99]], dtype=torch.uint8, device=dev)
    m_scl = scl_to_cloud_mask(scl).cpu().numpy()[0]
    # Out-of-range SCL code 99 must map to 255 NoData (NOT 0 Clear!)
    assert m_scl.tolist() == [255, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 255]

    # Additional whiteness + NIR/SWIR1 test (default nodata_val=-32768 for harmonized signed SR):
    # px0: bright white cloud -> 1
    # px1: clear green veg -> 0
    # px2: NoData (-32768) -> 255
    # px3: dark negative post-N0400 reflectance -> 0 (MUST NOT be flagged as white cloud!)
    # px4: single-band NoData (only B11 == -32768) -> 255 (OR across all 5 bands!)
    nd = const.Int16_NoData
    m_add = additional_cloud_mask(
        torch.tensor([[5000, 400, nd, -500, 5000]], dtype=torch.int16, device=dev),
        torch.tensor([[5000, 800, nd, -500, 5000]], dtype=torch.int16, device=dev),
        torch.tensor([[5000, 500, nd, -500, 5000]], dtype=torch.int16, device=dev),
        torch.tensor([[6000, 5000, nd, -600, 6000]], dtype=torch.int16, device=dev),
        torch.tensor([[2000, 1500, nd, -200, nd]], dtype=torch.int16, device=dev),
    ).cpu().numpy()[0]
    assert m_add.tolist() == [1, 0, 255, 0, 255]

    a = torch.tensor([[0, 0, 1, 255, 1]], dtype=torch.uint8, device=dev)
    b = torch.tensor([[0, 1, 0, 0, 255]], dtype=torch.uint8, device=dev)
    assert union_cloud_masks(a, b).cpu().numpy()[0].tolist() == [0, 1, 1, 255, 255]

    def custom_zero_mask(scene, target_hw, **kw):
        return np.zeros(target_hw, dtype=np.uint8)

    custom_name, custom_fn = build_cloud_masker(custom_zero_mask)
    assert custom_name == "custom_zero_mask"
    assert custom_fn(None, target_hw=(4, 4), device=dev).shape == (4, 4)


def _build_synthetic_s2_safes(tmp_path: Path) -> tuple[Path, Path, Path]:
    s2_root = tmp_path / "s2_raw" / "2022"
    shp_path = Path(_write_poly_shp(tmp_path / "shp" / "N40W100.shp", -100.009, 40.000, -100.000, 40.009))
    csv_path = tmp_path / "deg_join.csv"
    csv_path.write_text("utm_tile,deg_tile\n14TNL,N40W100\n", encoding="utf-8")

    ULX, ULY = 413600.0, 4429600.0
    H10, W10 = 160, 160
    H20, W20 = 80, 80
    geos10 = (ULX, 10.0, 0.0, ULY, 0.0, -10.0)
    geos20 = (ULX, 20.0, 0.0, ULY, 0.0, -20.0)

    def create_safe(date_str: str, period_idx: int, *, cloudy_soy: bool = False):
        safe_name = f"S2A_MSIL2A_{date_str}T170000_N0400_R126_T14TNL_{date_str}T210000.SAFE"
        gran_sub = f"L2A_T14TNL_A000001_{date_str}T170000"
        safe_root = s2_root / "14TNL" / safe_name
        gdir = safe_root / "GRANULE" / gran_sub
        r10_dir = gdir / "IMG_DATA" / "R10m"
        r20_dir = gdir / "IMG_DATA" / "R20m"
        prefix = f"T14TNL_{date_str}T170000"

        _build_full_s2_mtd_tl_xml(gdir / "MTD_TL.xml", "14TNL", f"{date_str}T170000", H10, W10, ULX, ULY, 32614)

        p_off = (period_idx - 13) * 150
        band_profiles = {
            "B02": (400, 500, 1400),
            "B03": (700, 800, 1800),
            "B04": (600, 1100, 2200),
            "B05": (1100, 1400, 2300),
            "B06": (3200, 2600, 2400),
            "B07": (4600, 3400, 2500),
            "B08": (5600 + p_off, 3600 + 2 * p_off, 2100),
            "B8A": (5600 + p_off, 3600 + 2 * p_off, 2100),
            "B11": (1400, 3200 - p_off // 2, 4600),
            "B12": (800, 2200 - p_off // 2, 3800),
        }

        def make_zone_arr(h: int, w: int, vals_3: tuple[int, int, int]) -> np.ndarray:
            r1, r2, r3 = (70, 104, 126) if h == 160 else (35, 52, 63)
            arr = np.zeros((h, w), dtype=np.uint16)
            arr[:r1, :] = vals_3[0] + 1000
            arr[r1:r2, :] = vals_3[1] + 1000
            arr[r2:r3, :] = vals_3[2] + 1000
            return arr

        for b in const.S2_SR_LIST_10m:
            _write_raster(r10_dir / f"{prefix}_{b}_10m.jp2", make_zone_arr(H10, W10, band_profiles[b]),
                          gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos10, epsg=32614, driver_name="JP2OpenJPEG")
        _write_raster(r10_dir / f"{prefix}_AOT_10m.jp2", np.full((H10, W10), 100, dtype=np.uint16),
                      gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos10, epsg=32614, driver_name="JP2OpenJPEG")
        for b in const.S2_SR_LIST_20m:
            _write_raster(r20_dir / f"{prefix}_{b}_20m.jp2", make_zone_arr(H20, W20, band_profiles[b]),
                          gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos20, epsg=32614, driver_name="JP2OpenJPEG")

        scl = np.zeros((H20, W20), dtype=np.uint8)
        scl[:35, :] = 4
        scl[35:52, :] = 9 if cloudy_soy else 4
        scl[52:63, :] = 5
        _write_raster(r20_dir / f"{prefix}_SCL_20m.jp2", scl,
                      gdal_dtype=gdal.GDT_Byte, nodata=None, geos=geos20, epsg=32614, driver_name="JP2OpenJPEG")

    create_safe("20220505", 13, cloudy_soy=False)
    create_safe("20220515", 14, cloudy_soy=True)
    create_safe("20220604", 16, cloudy_soy=False)
    create_safe("20220614", 17, cloudy_soy=False)

    return s2_root, shp_path, csv_path


def test_fused_s2_pipeline_end_to_end_cpu_gpu_yaml_cli(tmp_path: Path):
    import pystac
    from rio_cogeo.cogeo import cog_validate

    s2_root, shp_path, csv_path = _build_synthetic_s2_safes(tmp_path)
    before_files = sorted(str(p.relative_to(s2_root)) for p in s2_root.rglob("*"))

    # Invalid BRDF band (B01) must fail upfront
    with pytest.raises(ValueError, match="Unsupported BRDF-supported Sentinel-2 band"):
        run_s2_pipeline("N40W100", "2022.13", "2022.17", indir=s2_root, outdir=tmp_path / "bad_b", bands=["B01"], apply_brdf=True)

    results_by_dev = {}
    for dev_str in _available_devices():
        res = run_s2_pipeline(
            deg_tile="N40W100",
            start="2022.13",
            end="2022.17",
            indir=s2_root,
            outdir=tmp_path / f"s2_out_{dev_str}",
            tile_join_csv=csv_path,
            ref_shp=shp_path,
            frequency="10d",
            resolution=0.0005,
            bands=["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"],
            vi_list=ALL_VI_NAMES,
            vi_rank_band="NDVI",
            metrics_bands=["NBAR_B04", "NBAR_B08", "NDVI"],
            cloud_backend="fmask_scl_union",
            apply_brdf=True,
            device=dev_str,
            compile_mode="default" if dev_str == "cuda" else None,
            cache_dir=tmp_path / "lut_cache",
            tile_chunk_rows=40,
            validate_cog=True,
        )
        results_by_dev[dev_str] = res

        after_files = sorted(str(p.relative_to(s2_root)) for p in s2_root.rglob("*"))
        assert after_files == before_files, "run_s2_pipeline mutated input .SAFE directory!"

        assert [i.to_string() for i in res.processed_intervals] == ["2022.13", "2022.14", "2022.16", "2022.17"]
        assert res.dst_grid.shape == (18, 18)
        assert res.cloud_backend == "fmask_scl_union"

        exp_nbar_b08_13 = _oracle_brdf_nbar(5600.0, 30.0, 340.5, 8.0, 355.0, "B08")
        with rasterio.open(res.composite_cogs["2022.13"]["sr"]) as ds:
            assert ds.compression.name.upper() == "ZSTD"
            assert ds.nodata == const.Int16_NoData
            b_idx = {d: i + 1 for i, d in enumerate(ds.descriptions)}
            b08_13 = ds.read(b_idx["NBAR_B08"])
            assert abs(int(b08_13[2, 9]) - exp_nbar_b08_13) <= 2
            assert int(b08_13[17, 9]) == const.Int16_NoData

        with rasterio.open(res.composite_cogs["2022.14"]["obs"]) as ds_obs, \
             rasterio.open(res.composite_cogs["2022.14"]["sr"]) as ds_sr14, \
             rasterio.open(res.composite_cogs["2022.14"]["meta_doy"]) as ds_doy14:
            all_o = ds_obs.read(1)
            val_o = ds_obs.read(2)
            assert int(all_o[8, 9]) == 1 and int(val_o[8, 9]) == 0
            assert int(all_o[17, 9]) == 255 and int(val_o[17, 9]) == 255
            b_idx = {d: i + 1 for i, d in enumerate(ds_sr14.descriptions)}
            d_idx = {d: i + 1 for i, d in enumerate(ds_doy14.descriptions)}
            assert int(ds_doy14.read(d_idx["MetaDoy-NBAR_B08"])[8, 9]) == -1
            assert int(ds_sr14.read(b_idx["NBAR_B08"])[8, 9]) > 3000

        with rasterio.open(res.composite_cogs["2022.13"]["sr"]) as ds_sr, \
             rasterio.open(res.composite_cogs["2022.13"]["vi"]) as ds_vi:
            sr_idx = {d: i + 1 for i, d in enumerate(ds_sr.descriptions)}
            vi_idx = {d: i + 1 for i, d in enumerate(ds_vi.descriptions)}
            px_13 = {
                "blue": int(ds_sr.read(sr_idx["NBAR_B02"])[2, 9]),
                "green": int(ds_sr.read(sr_idx["NBAR_B03"])[2, 9]),
                "red": int(ds_sr.read(sr_idx["NBAR_B04"])[2, 9]),
                "re1": int(ds_sr.read(sr_idx["NBAR_B05"])[2, 9]),
                "re2": int(ds_sr.read(sr_idx["NBAR_B06"])[2, 9]),
                "re3": int(ds_sr.read(sr_idx["NBAR_B07"])[2, 9]),
                "nir": int(ds_sr.read(sr_idx["NBAR_B08"])[2, 9]),
                "swir1": int(ds_sr.read(sr_idx["NBAR_B11"])[2, 9]),
                "swir2": int(ds_sr.read(sr_idx["NBAR_B12"])[2, 9]),
            }
            oracle_13 = _oracle_all_12_vis(px_13)
            for vname in ALL_VI_NAMES:
                expected = const.Int16_NoData if oracle_13[vname] is None else int(oracle_13[vname])
                assert int(ds_vi.read(vi_idx[vname])[2, 9]) == expected

        b08_ts, ndvi_ts = [], []
        for intv_s in ["2022.13", "2022.14", "2022.16", "2022.17"]:
            with rasterio.open(res.composite_cogs[intv_s]["sr"]) as ds:
                b08_ts.append(int(ds.read(ds.descriptions.index("NBAR_B08") + 1)[2, 9]))
            with rasterio.open(res.composite_cogs[intv_s]["vi"]) as ds:
                ndvi_ts.append(int(ds.read(ds.descriptions.index("NDVI") + 1)[2, 9]))
        exp_self = _oracle_27_metrics_1d(np.array(b08_ts, dtype=np.float64))
        exp_vi = _oracle_27_metrics_1d(np.array(b08_ts, dtype=np.float64), rank_vals=np.array(ndvi_ts, dtype=np.float64))
        with rasterio.open(res.metric_cogs["NBAR_B08"]) as ds_m:
            assert ds_m.count == 54 and ds_m.nodata == const.Int16_NoData
            m_idx = {d: i + 1 for i, d in enumerate(ds_m.descriptions)}
            for sk in SELF_METRIC_NAMES:
                assert int(ds_m.read(m_idx[sk])[2, 9]) == exp_self[sk]
                assert int(ds_m.read(m_idx[f"{sk}.NDVI"])[2, 9]) == exp_vi[sk]
            assert np.all(ds_m.read()[:, 17, 9] == const.Int16_NoData)

        all_cogs = [p for m in res.composite_cogs.values() for p in m.values()] + list(res.metric_cogs.values())
        for cog_p in all_cogs:
            ok, errs, _ = cog_validate(str(cog_p))
            assert ok, f"Invalid COG {cog_p}: {errs}"

        assert res.stac_catalog is not None and res.stac_catalog.is_file()
        cat = pystac.Catalog.from_file(str(res.stac_catalog))
        items = list(cat.get_items(recursive=True))
        assert len(items) == 5
        for it in items:
            for asset in it.assets.values():
                assert not Path(asset.href).is_absolute()
                assert Path(asset.get_absolute_href()).is_file()

    if "cuda" in results_by_dev:
        rc, rg = results_by_dev["cpu"], results_by_dev["cuda"]
        for intv_s in rc.composite_cogs:
            for k in rc.composite_cogs[intv_s]:
                with rasterio.open(rc.composite_cogs[intv_s][k]) as dc, rasterio.open(rg.composite_cogs[intv_s][k]) as dg:
                    assert np.array_equal(dc.read(), dg.read()), f"S2 CPU vs CUDA mismatch in {intv_s}/{k}"
        for bname in rc.metric_cogs:
            with rasterio.open(rc.metric_cogs[bname]) as dc, rasterio.open(rg.metric_cogs[bname]) as dg:
                assert np.array_equal(dc.read(), dg.read()), f"S2 CPU vs CUDA mismatch in metrics/{bname}"

    # Regression: scl_add_union MUST harmonize N0400 so healthy Corn pixels are NOT wiped out as cloud!
    yaml_cfg = tmp_path / "run_s2.yaml"
    yaml_cfg.write_text(
        "\n".join([
            "deg_tile: N40W100",
            'start: "2022.13"',
            'end: "2022.17"',
            f"indir: {s2_root}",
            f"outdir: {tmp_path / 'yaml_s2'}",
            f"tile_join_csv: {csv_path}",
            f"ref_shp: {shp_path}",
            "frequency: 10d",
            "resolution: 0.0005",
            "bands: [B02, B03, B04, B08, B8A, B11, B12]",
            "vi_list: [NDVI, NDWI]",
            "metrics_bands: [NBAR_B08, NDVI]",
            "cloud_backend: scl_add_union",
            "apply_brdf: false",
            "device: cpu",
        ]),
        encoding="utf-8",
    )
    res_yaml = run_s2_from_yaml(yaml_cfg, apply_brdf=True, cache_dir=tmp_path / "lut_cache")
    assert res_yaml.cloud_backend == "scl_add_union"
    with rasterio.open(res_yaml.composite_cogs["2022.13"]["sr"]) as ds_add:
        b08_add = ds_add.read(ds_add.descriptions.index("NBAR_B08") + 1)
        assert int(b08_add[2, 9]) > 4500, f"Corn pixel falsely masked by scl_add_union: {b08_add[2, 9]}"

    # CLI two-way boolean override: YAML has apply_brdf: false -> CLI --apply_brdf overrides to True!
    cli_out = tmp_path / "cli_s2"
    proc = subprocess.run(
        [
            sys.executable, "script/s2/run_s2_ard.py",
            "--config", str(yaml_cfg),
            "--cloud_backend", "scl_only",
            "--apply_brdf",
            "--outdir", str(cli_out),
            "--cache_dir", str(tmp_path / "lut_cache"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (cli_out / "stac" / "catalog.json").is_file()


def test_fused_s2_pipeline_scientific_oracle_e2e(tmp_path: Path):
    s2_root, shp_path, csv_path = _build_synthetic_s2_safes(tmp_path)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res_fused = run_s2_pipeline(
        deg_tile="N40W100",
        start="2022.13",
        end="2022.17",
        indir=s2_root,
        outdir=tmp_path / "s2_oracle",
        tile_join_csv=csv_path,
        ref_shp=shp_path,
        frequency="10d",
        resolution=0.0005,
        bands=["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"],
        vi_list=ALL_VI_NAMES,
        vi_rank_band="NDVI",
        metrics_bands=["NBAR_B04", "NBAR_B08", "NDVI"],
        cloud_backend="fmask_scl_union",
        preserve_signed_sr=False,
        device=dev,
        write_stac=False,
        cache_dir=tmp_path / "lut_cache_oracle",
    )

    role_map = {
        "blue": "NBAR_B02", "green": "NBAR_B03", "red": "NBAR_B04",
        "re1": "NBAR_B05", "re2": "NBAR_B06", "re3": "NBAR_B07",
        "nir": "NBAR_B08", "swir1": "NBAR_B11", "swir2": "NBAR_B12",
    }
    intv_order = ["2022.13", "2022.14", "2022.16", "2022.17"]
    assert list(res_fused.composite_cogs.keys()) == intv_order

    ts_b04, ts_b08, ts_ndvi = [], [], []
    for intv_s in intv_order:
        with rasterio.open(res_fused.composite_cogs[intv_s]["sr"]) as ds_sr, \
             rasterio.open(res_fused.composite_cogs[intv_s]["vi"]) as ds_vi:
            sr_map = {d: ds_sr.read(i + 1) for i, d in enumerate(ds_sr.descriptions)}
            vi_map = {d: ds_vi.read(i + 1) for i, d in enumerate(ds_vi.descriptions)}
            ts_b04.append(sr_map["NBAR_B04"])
            ts_b08.append(sr_map["NBAR_B08"])
            ts_ndvi.append(vi_map["NDVI"])

            # Out-of-swath bottom rows remain Int16_NoData
            assert np.all(sr_map["NBAR_B08"][-2:, :] == const.Int16_NoData)
            assert np.all(vi_map["NDVI"][-2:, :] == const.Int16_NoData)
            # Healthy Corn row (row 2) is valid in every period
            assert int(sr_map["NBAR_B08"][2, 9]) > 4500

            # Check all 12 VIs at representative valid pixels against independent published formulas
            for r in (2, 8, 13):
                c = 9
                px = {role: int(sr_map[bname][r, c]) for role, bname in role_map.items()}
                if any(v == const.Int16_NoData for v in px.values()):
                    continue
                oracle_vi = _oracle_all_12_vis({k: float(v) for k, v in px.items()})
                for vname in ALL_VI_NAMES:
                    got = int(vi_map[vname][r, c])
                    exp = oracle_vi[vname]
                    if exp is None:
                        assert got == const.Int16_NoData
                    else:
                        assert abs(got - exp) <= 1, f"{intv_s} {vname} ({r},{c}): {got} vs {exp}"

    # Verify cloudy Soy row (row 8) in 2022.14 is linearly gap-filled between 2022.13 and 2022.16
    v13, v14, v16 = int(ts_b08[0][8, 9]), int(ts_b08[1][8, 9]), int(ts_b08[2][8, 9])
    assert min(v13, v16) <= v14 <= max(v13, v16), f"Gap-fill out of bracket: {v13}, {v14}, {v16}"

    # Verify all 54 metrics for NBAR_B04 & NBAR_B08 against independent 1D oracle
    b04_cube = np.stack(ts_b04, axis=0)
    b08_cube = np.stack(ts_b08, axis=0)
    ndvi_cube = np.stack(ts_ndvi, axis=0)
    for bname, cube in (("NBAR_B04", b04_cube), ("NBAR_B08", b08_cube)):
        with rasterio.open(res_fused.metric_cogs[bname]) as ds_m:
            m_map = {d: ds_m.read(i + 1) for i, d in enumerate(ds_m.descriptions)}
        for r in (2, 8, 13, 17):
            c = 9
            v = cube[:, r, c].astype(np.float64)
            v[cube[:, r, c] == const.Int16_NoData] = np.nan
            rk = ndvi_cube[:, r, c].astype(np.float64)
            rk[ndvi_cube[:, r, c] == const.Int16_NoData] = np.nan
            o_self = _oracle_27_metrics_1d(v, None, nodata=const.Int16_NoData)
            o_vi = _oracle_27_metrics_1d(v, rk, nodata=const.Int16_NoData)
            for k, exp in o_self.items():
                assert abs(int(m_map[k][r, c]) - exp) <= 1, f"{bname}.{k} ({r},{c}): {m_map[k][r, c]} vs {exp}"
            for k, exp in o_vi.items():
                assert abs(int(m_map[f"{k}.NDVI"][r, c]) - exp) <= 1, f"{bname}.{k}.NDVI ({r},{c}): {m_map[f'{k}.NDVI'][r, c]} vs {exp}"


def test_s2_compute_and_pipeline_regressions(tmp_path: Path):
    from datetime import datetime, timezone

    from rasterio.transform import from_origin

    from awards.compute.s2_brdf import S2_BRDF_PARAMS, li_sparse_r_kernel, prepare_solar_5km, ross_thick_kernel
    from awards.compute.s2_cloud import build_cloud_masker, map_category_to_cloud_mask
    from awards.compute.s2_preprocess import S2AngleGrids5km, parse_s2_angles_xml, resample_s2_band
    from awards.io.cog_writer import write_cog
    from awards.io.stac_discovery import SceneRecord

    devices = _available_devices()

    # s2_preprocess: uint16 resampling, uint8 nodata=255 bicubic overshoot guard, xmlns XML
    u16_band = np.array([[100, 200, 0, 0], [300, 400, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint16)
    u8_edge = np.zeros((8, 8), dtype=np.uint8)
    u8_edge[:4, :4] = 254
    u8_edge[4:, :] = 255
    for dev in devices:
        for mode in ("nearest", "bilinear", "bicubic"):
            r16 = resample_s2_band(u16_band, (8, 8), mode=mode, nodata=0, device=dev)
            assert r16.dtype == torch.uint16 and r16.shape == (8, 8)
        r8 = resample_s2_band(u8_edge, (16, 16), mode="bicubic", nodata=255, device=dev)
        assert (r8[:6, :6].cpu().numpy() != 255).all()

    xml_ns = tmp_path / "MTD_TL_ns.xml"
    xml_ns.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<Level-1C_Tile_ID xmlns="https://psd-14.sentinel2.eo.esa.int/PSD/S2_PDI_Level-2A_Tile_Metadata.xsd">
  <Geometric_Info><Tile_Angles>
    <Sun_Angles_Grid>
      <Zenith><Values_List><VALUES>30 31</VALUES><VALUES>32 33</VALUES></Values_List></Zenith>
      <Azimuth><Values_List><VALUES>150 151</VALUES><VALUES>152 153</VALUES></Values_List></Azimuth>
    </Sun_Angles_Grid>
    <Viewing_Incidence_Angles_Grids bandId="3" detectorId="1">
      <Zenith><Values_List><VALUES>5 5</VALUES><VALUES>5 5</VALUES></Values_List></Zenith>
      <Azimuth><Values_List><VALUES>100 100</VALUES><VALUES>100 100</VALUES></Values_List></Azimuth>
    </Viewing_Incidence_Angles_Grids>
    <Viewing_Incidence_Angles_Grids bandId="7" detectorId="1">
      <Zenith><Values_List><VALUES>5 5</VALUES><VALUES>5 5</VALUES></Values_List></Zenith>
      <Azimuth><Values_List><VALUES>100 100</VALUES><VALUES>100 100</VALUES></Values_List></Azimuth>
    </Viewing_Incidence_Angles_Grids>
    <Viewing_Incidence_Angles_Grids bandId="11" detectorId="1">
      <Zenith><Values_List><VALUES>5 5</VALUES><VALUES>5 5</VALUES></Values_List></Zenith>
      <Azimuth><Values_List><VALUES>100 100</VALUES><VALUES>100 100</VALUES></Values_List></Azimuth>
    </Viewing_Incidence_Angles_Grids>
  </Tile_Angles></Geometric_Info>
</Level-1C_Tile_ID>""",
        encoding="utf-8",
    )
    ang = parse_s2_angles_xml(xml_ns)
    assert ang.sza.shape == (2, 2) and "B04" in ang.vza and "B11" in ang.vza

    # s2_brdf: fused trig c-factor matches separate RossThick + LiSparseR to float64 precision
    rng = np.random.default_rng(17)
    sza = torch.tensor(rng.uniform(5.0, 75.0, (128, 128)), dtype=torch.float64)
    saa = torch.tensor(rng.uniform(0.0, 360.0, (128, 128)), dtype=torch.float64)
    vza = torch.tensor(rng.uniform(0.0, 12.0, (128, 128)), dtype=torch.float64)
    vaa = torch.tensor(rng.uniform(0.0, 360.0, (128, 128)), dtype=torch.float64)
    f_iso, f_vol, f_geo = S2_BRDF_PARAMS["B08"]
    c_fused = brdf_c_factor(sza, saa, vza, vaa, f_iso, f_vol, f_geo)
    zeros = torch.zeros_like(sza)
    rho_n = f_iso + f_vol * ross_thick_kernel(sza, zeros, zeros) + f_geo * li_sparse_r_kernel(sza, zeros, zeros)
    rho_o = f_iso + f_vol * ross_thick_kernel(sza, vza, vaa - saa) + f_geo * li_sparse_r_kernel(sza, vza, vaa - saa)
    assert float((c_fused - rho_n / rho_o).abs().max().item()) < 1e-13

    g5 = S2AngleGrids5km(
        sza=np.linspace(25.0, 35.0, 23 * 23).reshape(23, 23),
        saa=np.linspace(140.0, 160.0, 23 * 23).reshape(23, 23),
        vza={"B08": np.abs(np.linspace(-10.0, 10.0, 23))[None, :].repeat(23, axis=0)},
        vaa={"B08": np.where(np.linspace(-10.0, 10.0, 23)[None, :] < 0, 105.0, 285.0).repeat(23, axis=0)},
    )
    sr_img = rng.integers(500, 5000, size=(256, 256), dtype=np.int16)
    solar = prepare_solar_5km(g5)
    nbar_cpu = apply_s2_brdf_from_5km(sr_img, "B08", g5, precomputed_solar=solar, device="cpu")
    assert torch.equal(nbar_cpu, apply_s2_brdf_from_5km(sr_img, "B08", g5, device="cpu"))
    for dev in devices:
        if dev != "cpu":
            nbar_d = apply_s2_brdf_from_5km(sr_img, "B08", g5, precomputed_solar=solar, device=dev).cpu()
            assert int((nbar_cpu.to(torch.int32) - nbar_d.to(torch.int32)).abs().max().item()) <= 1

    # s2_cloud: uint16 + custom callable OOB/NaN/Inf -> 255 on all devices
    dummy = SceneRecord(scene_id="S2_TEST", sensor="S2A", tile="14TNL", sensing_time=datetime(2024, 7, 1, tzinfo=timezone.utc), assets={})
    _, custom_fn = build_cloud_masker(lambda scene, **kw: np.array([[-1.0, 0.0, 1.0, 300.0, np.nan, np.inf]], dtype=np.float32))
    for dev in devices:
        m16 = map_category_to_cloud_mask(np.array([[0, 4, 8, 999]], dtype=np.uint16), cloud_codes=(8,), clear_codes=(4,), nodata_codes=(0,), device=dev)
        assert m16.cpu().tolist() == [[255, 0, 1, 255]]
        cm = custom_fn(dummy, target_hw=(1, 6), device=dev)
        assert cm.cpu().tolist() == [[255, 0, 1, 255, 255, 255]]

    # s2.py: T-prefix tile + native 20m BRDF on B11 + overwrite=False early exit
    tf_10m = from_origin(500000.0, 4500000.0, 10.0, 10.0)
    tf_20m = from_origin(500000.0, 4500000.0, 20.0, 20.0)
    s2_in = tmp_path / "s2_reg_in"
    b04_p = write_cog(s2_in / "B04.tif", np.full((32, 32), 2000, dtype=np.uint16), transform=tf_10m, crs="EPSG:32614", nodata=0, blocksize=64)
    b08_p = write_cog(s2_in / "B08.tif", np.full((32, 32), 4500, dtype=np.uint16), transform=tf_10m, crs="EPSG:32614", nodata=0, blocksize=64)
    b11_p = write_cog(s2_in / "B11.tif", np.full((16, 16), 3000, dtype=np.uint16), transform=tf_20m, crs="EPSG:32614", nodata=0, blocksize=64)
    scl_p = write_cog(s2_in / "SCL.tif", np.full((16, 16), 4, dtype=np.uint8), transform=tf_20m, crs="EPSG:32614", nodata=0, blocksize=64)
    rec = SceneRecord(
        scene_id="S2A_MSIL2A_20240703T170000_N0510_R083_T14TNL_20240703T200000",
        sensor="S2A", tile="T14TNL",
        sensing_time=datetime(2024, 7, 3, 17, 0, tzinfo=timezone.utc),
        assets={"B04": str(b04_p), "B08": str(b08_p), "B11": str(b11_p), "SCL": str(scl_p), "MTD_TL": str(xml_ns)},
    )
    s2_out = tmp_path / "s2_reg_out"
    r1 = run_s2_pipeline(
        "N40W099", "2024.19", "2024.19", scenes=[rec], utm_tiles=["14TNL"], outdir=s2_out,
        bounds=(-99.005, 40.640, -98.995, 40.650), resolution=0.002,
        bands=("B04", "B08", "B11"), vi_list=("NDVI",), cloud_backend="scl_only",
        apply_brdf=True, write_stac=False, device="cpu", overwrite=True,
    )
    assert "NBAR_B11" in r1.bands and len(r1.metric_cogs) == 4
    r2 = run_s2_pipeline(
        "N40W099", "2024.19", "2024.19", scenes=[rec], utm_tiles=["14TNL"], outdir=s2_out,
        bounds=(-99.005, 40.640, -98.995, 40.650), resolution=0.002,
        bands=("B04", "B08", "B11"), vi_list=("NDVI",), cloud_backend="scl_only",
        apply_brdf=True, write_stac=False, device="cpu", overwrite=False,
    )
    assert "warp_lut" not in r2.timings_sec
