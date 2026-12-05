"""
Zero-mock end-to-end integration tests for the core AWARDS v1 algorithms
that must be preserved in v2.

Requires real GDAL (`osgeo.gdal` + `gdal_calc.py`), RIOS, rasterio, Numba,
and scikit-learn. Automatically skipped when GDAL is unavailable locally.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

gdal = pytest.importorskip("osgeo.gdal")
ogr = pytest.importorskip("osgeo.ogr")
osr = pytest.importorskip("osgeo.osr")
gdalconst = pytest.importorskip("osgeo.gdalconst")

gdal.UseExceptions()
ogr.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers for real GeoTIFF & Shapefile fixtures
# ---------------------------------------------------------------------------

def _wkt_from_epsg(epsg: int) -> str:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def _write_tif(
    path: Path,
    arr: np.ndarray,
    *,
    gdal_dtype: int,
    nodata: float | int | None,
    geos: tuple[float, float, float, float, float, float] = (500000.0, 10.0, 0.0, 4500000.0, 0.0, -10.0),
    epsg: int = 32614,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = arr.shape
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), cols, rows, 1, gdal_dtype, options=["COMPRESS=LZW", "TILED=YES"])
    ds.SetGeoTransform(geos)
    ds.SetProjection(_wkt_from_epsg(epsg))
    band = ds.GetRasterBand(1)
    band.WriteArray(arr)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None
    return str(path)


def _read_tif(path: str | Path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    assert ds is not None, f"Failed to open raster: {path}"
    band = ds.GetRasterBand(1)
    arr = band.ReadAsArray()
    nodata = band.GetNoDataValue()
    dtype = band.DataType
    geos = ds.GetGeoTransform()
    ds = None
    return arr, nodata, dtype, geos


def _write_polygon_shp(path: Path, minx: float, miny: float, maxx: float, maxy: float, epsg: int = 4326) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if path.exists():
        drv.DeleteDataSource(str(path))
    ds = drv.CreateDataSource(str(path))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    layer = ds.CreateLayer("tile", srs, ogr.wkbPolygon)
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)]:
        ring.AddPoint(x, y)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(layer.GetLayerDefn())
    feat.SetGeometry(poly)
    layer.CreateFeature(feat)
    feat = None
    ds = None
    return str(path)


# ---------------------------------------------------------------------------
# 1. Sentinel-2 BOA Harmonization & Cloud Masking (real gdal_calc.py)
# ---------------------------------------------------------------------------

def test_s2_harmonize_l2a_and_cloud_masking_real_gdal(tmp_path):
    from awards.basic_process import band_math_range, harmonize_l2a
    from awards.common import const
    from awards.s2.preprocess.core import apply_mask, scl_mask, union_mask

    # 1a. BOA offset harmonization (baseline >= N0400): UInt16 input with values <1000, ==1000, >1000
    raw_sr = np.array([[0, 500, 999, 1000, 1001, 5000]], dtype=np.uint16)
    in_sr = _write_tif(tmp_path / "raw_sr.tif", raw_sr, gdal_dtype=gdal.GDT_UInt16, nodata=0)
    out_harm = str(tmp_path / "harm_sr.tif")
    harmonize_l2a.do(in_sr, out_harm)

    arr_h, nd_h, dt_h, _ = _read_tif(out_harm)
    assert dt_h == gdal.GDT_UInt16
    assert nd_h == 0
    # 0..999 -> 0 (NO 32767 wrap!), 1000 -> 1 (preserved distinct from NoData), 1001 -> 1, 5000 -> 4000
    assert arr_h.tolist() == [[0, 0, 0, 1, 1, 4000]]

    # 1b. SCL mask: 0=NoData->255; 1,2,3,7,8,9,10,11->1; 4,5,6->0
    scl_arr = np.array([[0, 1, 3, 4, 5, 6, 8, 11]], dtype=np.uint8)
    in_scl = _write_tif(tmp_path / "scl.tif", scl_arr, gdal_dtype=gdal.GDT_Byte, nodata=None)
    out_scl_msk = str(tmp_path / "scl_msk.tif")
    scl_mask.do(in_scl, out_scl_msk, with_overwrite=True)
    arr_sm, _, dt_sm, _ = _read_tif(out_scl_msk)
    assert dt_sm == gdal.GDT_Byte
    assert arr_sm.tolist() == [[255, 1, 1, 0, 0, 0, 1, 1]]

    # 1c. Union mask: preserve 255 from either input; else 1 if either == 1; else 0
    fmask_arr = np.array([[0, 0, 0, 0, 1, 255, 0, 1]], dtype=np.uint8)
    in_fmask = _write_tif(tmp_path / "fmask.tif", fmask_arr, gdal_dtype=gdal.GDT_Byte, nodata=255)
    out_union = str(tmp_path / "union_msk.tif")
    union_mask.do(out_scl_msk, in_fmask, out_union, with_overwrite=True)
    arr_u, nd_u, _, _ = _read_tif(out_union)
    assert nd_u == 255
    assert arr_u.tolist() == [[255, 1, 1, 0, 1, 255, 1, 1]]

    # 1d. band_math_range + apply_mask: clamp to [0, 10000] -> -32768, then apply cloud mask
    nbar_arr = np.array([[2000, 3000, 4000, 2500, 3500, 4500, 12000, -50]], dtype=np.int16)
    in_nbar = _write_tif(tmp_path / "nbar.tif", nbar_arr, gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData)
    out_rng = str(tmp_path / "nbar_rng.tif")
    band_math_range.do(in_nbar, out_rng, min_val=0, max_val=10000, dtype=const.Int16, nodata=const.Int16_NoData)
    arr_r, nd_r, _, _ = _read_tif(out_rng)
    assert nd_r == const.Int16_NoData
    assert arr_r.tolist() == [[2000, 3000, 4000, 2500, 3500, 4500, const.Int16_NoData, const.Int16_NoData]]

    out_masked = str(tmp_path / "nbar_masked.tif")
    apply_mask.do(out_rng, out_union, out_masked, dtype=const.Int16, nodata=const.Int16_NoData, with_overwrite=True)
    arr_m, nd_m, dt_m, _ = _read_tif(out_masked)
    assert dt_m == gdal.GDT_Int16 and nd_m == const.Int16_NoData
    # Only pixel 3 is clear (union==0) and in [0, 10000]
    expected_m = [const.Int16_NoData] * 8
    expected_m[3] = 2500
    assert arr_m.tolist() == [expected_m]


# ---------------------------------------------------------------------------
# 2. Sentinel-2 Angle Gridding (MTD_TL.xml + RIOS) & Roy (2017) BRDF/NBAR
# ---------------------------------------------------------------------------

def _build_minimal_mtd_tl_xml(path: Path, nrows: int = 24, ncols: int = 24) -> str:
    """Create a valid 23x23 S2 MTD_TL.xml with azimuths >327.67 deg & crossing 0/360."""
    def _grid_xml(vals_23x23: np.ndarray) -> str:
        rows = []
        for r in range(23):
            row_str = " ".join(f"{v:.4f}" for v in vals_23x23[r])
            rows.append(f"            <VALUES>{row_str}</VALUES>")
        return "<Values_List>\n" + "\n".join(rows) + "\n          </Values_List>"

    sza_grid = np.tile(np.linspace(25.0, 47.0, 23), (23, 1))
    # Solar azimuth > 327.67 deg (would overflow Int16!)
    saa_grid = np.full((23, 23), 340.50, dtype=np.float64)

    # View azimuth for B02=355 deg, B08=5 deg -> circular mean MUST be 0/360 deg (NOT 180!)
    vza_b02 = np.full((23, 23), 6.0)
    vaa_b02 = np.full((23, 23), 355.0)
    vza_b08 = np.full((23, 23), 10.0)
    vaa_b08 = np.full((23, 23), 5.0)

    xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-2A_Tile_ID xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/S2_PDI_Level-2A_Tile_Metadata.xsd">
  <n1:General_Info>
    <PVI_FILENAME>GRANULE/L2A_T14TNL_A000001_20220711T170000/QI_DATA/T14TNL_20220711T170000_PVI.jp2</PVI_FILENAME>
  </n1:General_Info>
  <n1:Geometric_Info>
    <Tile_Geocoding>
      <HORIZONTAL_CS_CODE>EPSG:32614</HORIZONTAL_CS_CODE>
      <Size resolution="10">
        <NROWS>{nrows}</NROWS>
        <NCOLS>{ncols}</NCOLS>
      </Size>
      <Geoposition resolution="10">
        <ULX>500000</ULX>
        <ULY>4500000</ULY>
        <XDIM>10</XDIM>
        <YDIM>-10</YDIM>
      </Geoposition>
    </Tile_Geocoding>
    <Tile_Angles>
      <Sun_Angles_Grid>
        <Zenith>
          <COL_STEP unit="m">5000</COL_STEP>
          <ROW_STEP unit="m">5000</ROW_STEP>
          {_grid_xml(sza_grid)}
        </Zenith>
        <Azimuth>
          <COL_STEP unit="m">5000</COL_STEP>
          <ROW_STEP unit="m">5000</ROW_STEP>
          {_grid_xml(saa_grid)}
        </Azimuth>
      </Sun_Angles_Grid>
      <Viewing_Incidence_Angles_Grids bandId="1" detectorId="1">
        <Zenith>{_grid_xml(vza_b02)}</Zenith>
        <Azimuth>{_grid_xml(vaa_b02)}</Azimuth>
      </Viewing_Incidence_Angles_Grids>
      <Viewing_Incidence_Angles_Grids bandId="7" detectorId="1">
        <Zenith>{_grid_xml(vza_b08)}</Zenith>
        <Azimuth>{_grid_xml(vaa_b08)}</Azimuth>
      </Viewing_Incidence_Angles_Grids>
    </Tile_Angles>
  </n1:Geometric_Info>
</n1:Level-2A_Tile_ID>
"""
    path.write_text(xml_text)
    return str(path)


def test_s2_angle_gridding_and_brdf_nbar_real_gdal_rios(tmp_path):
    from awards.common import const
    from awards.s2.brdf import brdf_correct, c_factor, rios_impl_brdf, solar_angle_band, view_angle_band

    xml_path = _build_minimal_mtd_tl_xml(tmp_path / "MTD_TL.xml", nrows=24, ncols=24)
    ang_dir = tmp_path / "angles"
    ang_dir.mkdir()

    solar_angle_band.do(xml_path, str(ang_dir), resolution=10, with_overwrite=True)
    view_angle_band.do(xml_path, str(ang_dir), resolution=10, band_list=["B02", "B08"], with_overwrite=True)

    sza_tif = ang_dir / "T14TNL_20220711T170000_SZA_10m.tif"
    saa_tif = ang_dir / "T14TNL_20220711T170000_SAA_10m.tif"
    vza_mean_tif = ang_dir / "T14TNL_20220711T170000_VZA_Mean_10m.tif"
    vaa_mean_tif = ang_dir / "T14TNL_20220711T170000_VAA_Mean_10m.tif"
    vza_b08_tif = ang_dir / "T14TNL_20220711T170000_VZA_B08_10m.tif"
    vaa_b08_tif = ang_dir / "T14TNL_20220711T170000_VAA_B08_10m.tif"

    arr_sza, _, dt_sza, _ = _read_tif(sza_tif)
    arr_saa, _, dt_saa, _ = _read_tif(saa_tif)
    arr_vza_m, _, dt_vza_m, _ = _read_tif(vza_mean_tif)
    arr_vaa_m, _, dt_vaa_m, _ = _read_tif(vaa_mean_tif)

    # All angle rasters MUST be UInt16 so 340.50 deg (34050) does NOT wrap negative!
    assert dt_sza == gdal.GDT_UInt16 and dt_saa == gdal.GDT_UInt16
    assert dt_vza_m == gdal.GDT_UInt16 and dt_vaa_m == gdal.GDT_UInt16
    assert arr_saa[12, 12] == 34050
    # Full 23x23 (109.8 km / 5 km = 21.96 grid intervals) extent at pixel centers
    tile_span = 109800.0 / 5000.0
    expected_c0 = round((25.0 + (0.5 / 24.0) * tile_span) * 100)
    expected_c23 = round((25.0 + (23.5 / 24.0) * tile_span) * 100)
    assert abs(int(arr_sza[0, 0]) - expected_c0) <= 1
    assert abs(int(arr_sza[0, -1]) - expected_c23) <= 1
    # View zenith mean of 6 deg & 10 deg == 8 deg (800)
    assert arr_vza_m[12, 12] == 800
    # Circular azimuth mean of 355 deg & 5 deg == 0 deg or 360 deg (NOT 180 deg = 18000!)
    assert int(arr_vaa_m[12, 12]) in (0, 36000)

    # Run BOTH brdf_correct.do and rios_impl_brdf.nbar on a real 24x24 UInt16 B08 raster
    sr_b08 = np.full((24, 24), 3000, dtype=np.uint16)
    sr_b08[0, 0] = 0  # NoData pixel
    in_b08 = _write_tif(tmp_path / "B08.tif", sr_b08, gdal_dtype=gdal.GDT_UInt16, nodata=0)

    out_nbar_direct = str(tmp_path / "NBAR_B08_direct.tif")
    out_nbar_rios = str(tmp_path / "NBAR_B08_rios.tif")
    brdf_correct.do(in_b08, "B08", str(sza_tif), str(saa_tif), str(vza_b08_tif), str(vaa_b08_tif),
                    out_nbar_direct, with_overwrite=True)
    rios_impl_brdf.nbar(in_b08, "B08", str(sza_tif), str(saa_tif), str(vza_b08_tif), str(vaa_b08_tif),
                        out_nbar_rios, nodata=0, with_overwrite=True)

    arr_d, nd_d, dt_d, _ = _read_tif(out_nbar_direct)
    arr_r, nd_r, dt_r, _ = _read_tif(out_nbar_rios)
    assert dt_d == gdal.GDT_Int16 and nd_d == const.Int16_NoData
    assert dt_r == gdal.GDT_Int16
    assert arr_d[0, 0] == const.Int16_NoData and arr_r[0, 0] == const.Int16_NoData
    assert np.array_equal(arr_d, arr_r)

    # Analytical oracle check at pixel (12, 12)
    param = c_factor.BRDF_PARAMS["B08"]
    sza_v = arr_sza[12, 12] / 100.0
    saa_v = arr_saa[12, 12] / 100.0
    vza_v = 10.0
    vaa_v = 5.0
    raa_v = abs(saa_v - vaa_v)
    if raa_v > 180.0:
        raa_v = 360.0 - raa_v
    num = c_factor.cal_modis_sr_term(np.array([sza_v]), np.array([0.0]), np.array([0.0]),
                                     param.f_iso, param.f_vol, param.f_geo)[0]
    den = c_factor.cal_modis_sr_term(np.array([sza_v]), np.array([vza_v]), np.array([raa_v]),
                                     param.f_iso, param.f_vol, param.f_geo)[0]
    expected_nbar = round((num / den) * 3000.0)
    assert abs(int(arr_d[12, 12]) - expected_nbar) <= 1


# ---------------------------------------------------------------------------
# 3. HLS Preprocessing: Fmask Bit Decoding, QA Hierarchy, Thermal Preservation
# ---------------------------------------------------------------------------

def test_hls_preprocess_qa_masking_and_thermal_real_gdal(tmp_path):
    from awards.common import const
    from awards.hls.preprocess import process_one_dir

    gran = "HLS.L30.T14TNL.2022005T170000.v2.0"
    indir = tmp_path / "in" / gran
    outdir = tmp_path / "out" / gran
    indir.mkdir(parents=True)
    outdir.mkdir(parents=True)

    # Pixel 0: clear low aerosol (0b01000000=64 -> CldMsk=0, Qa=1)
    # Pixel 1: clear high aerosol (0b11000000=192 -> CldMsk=0, Qa=2)
    # Pixel 2: cloud bit 1 set (0b00000010=2 -> CldMsk=1, Qa=0)
    # Pixel 3: fill 255 (-> CldMsk=255, Qa=255)
    fmask = np.array([[64, 192, 2, 255]], dtype=np.uint8)
    _write_tif(indir / f"{gran}.Fmask.tif", fmask, gdal_dtype=gdal.GDT_Byte, nodata=255)

    red = np.array([[1500, 1800, 9000, -9999]], dtype=np.int16)
    tir1 = np.array([[-500, 1200, 500, -9999]], dtype=np.int16)  # -5.00 C sub-freezing thermal!
    _write_tif(indir / f"{gran}.B04.tif", red, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    _write_tif(indir / f"{gran}.B10.tif", tir1, gdal_dtype=gdal.GDT_Int16, nodata=-9999)

    process_one_dir.do(
        str(indir), str(outdir), sensor=const.Sensor.L30, bands=["B04", "B10"],
        with_range_limit=True, with_overwrite=True, ignore_flag=True,
    )

    arr_cld, _, _, _ = _read_tif(outdir / f"{gran}.CldMsk.tif")
    arr_qa, _, _, _ = _read_tif(outdir / f"{gran}.Qa.tif")
    arr_b04, nd_b04, _, _ = _read_tif(outdir / f"{gran}.B04.tif")
    arr_b10, nd_b10, _, _ = _read_tif(outdir / f"{gran}.B10.tif")

    assert arr_cld.tolist() == [[0, 0, 1, 255]]
    assert arr_qa.tolist() == [[1, 2, 0, 255]]
    assert nd_b04 == -9999 and arr_b04.tolist() == [[1500, 1800, -9999, -9999]]
    # Sub-freezing thermal (-500) MUST be preserved while cloud/fill become -9999
    assert nd_b10 == -9999 and arr_b10.tolist() == [[-500, 1200, -9999, -9999]]


# ---------------------------------------------------------------------------
# 4. Serial Medoid Compositing with QA Hierarchy & Jan MetaDoy Integrity
# ---------------------------------------------------------------------------

def test_hls_serial_median_composite_real_gdal(tmp_path):
    from awards.common import const
    from awards.common.img import ImgSpace
    from awards.composite.core.serial import _band_basic_comp
    from awards.composite.core.strategy import CompositeFrequency, MedianComposite

    # 4 January dates with DOYs 1, 3, 5, 7 (< n_granules=4 for indices 0..3 -> used to corrupt MetaDoy!)
    # Pixel 0: mixed QA_CLEAR (DOY 1: 1000, DOY 5: 3000) + QA_HA (DOY 3: 9000, DOY 7: 9500) -> HA dropped, tie -> earliest DOY 1 (1000)
    # Pixel 1: HA only (DOY 3: 2000, DOY 7: 4000) -> retained, tie -> earliest DOY 3 (2000), QA=2
    # Pixel 2: 3 clear obs (DOY 1: 100, DOY 3: 500, DOY 5: 900) -> median is DOY 3 (500), QA=1
    # Pixel 3: all NoData -> -9999 / Int16_NoData / 255
    dates = [
        ("2022001", [1000, -9999, 100, -9999], [1, 0, 1, 255]),
        ("2022003", [9000, 2000, 500, -9999], [2, 2, 1, 255]),
        ("2022005", [3000, -9999, 900, -9999], [1, 0, 1, 255]),
        ("2022007", [9500, 4000, -9999, -9999], [2, 2, 0, 255]),
    ]
    band_files, qa_files = [], []
    for dstr, vals, qas in dates:
        gran = f"HLS.L30.T14TNL.{dstr}T170000.v2.0"
        bf = _write_tif(tmp_path / f"{gran}.Red.tif", np.array([vals], dtype=np.int16),
                        gdal_dtype=gdal.GDT_Int16, nodata=-9999)
        qf = _write_tif(tmp_path / f"{gran}.Qa.tif", np.array([qas], dtype=np.uint8),
                        gdal_dtype=gdal.GDT_Byte, nodata=255)
        band_files.append(bf)
        qa_files.append(qf)

    img_space = ImgSpace(const.Satellite.HLS, band_files)
    qa_space = ImgSpace(const.Satellite.HLS, qa_files)
    idx_doy = {0: 1, 1: 3, 2: 5, 3: 7}
    comp = MedianComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999])

    out_val = str(tmp_path / "out_Red.tif")
    out_idx = str(tmp_path / "out_MetaIdx.tif")
    out_doy = str(tmp_path / "out_MetaDoy.tif")
    out_qa = str(tmp_path / "out_MetaQa.tif")

    _band_basic_comp._core_do(
        img_space,
        meta_idx_out_tif=out_idx, meta_doy_out_tif=out_doy, comp_out_tif=out_val,
        composite=comp, idx_doy_dict=idx_doy, with_overwrite=True,
        qa_img_space=qa_space, meta_qa_out_tif=out_qa,
    )

    arr_v, nd_v, _, _ = _read_tif(out_val)
    arr_i, nd_i, dt_i, _ = _read_tif(out_idx)
    arr_d, nd_d, _, _ = _read_tif(out_doy)
    arr_q, nd_q, _, _ = _read_tif(out_qa)

    assert nd_v == -9999 and arr_v.tolist() == [[1000, 2000, 500, -9999]]
    assert dt_i == gdal.GDT_Int16 and nd_i == const.Int16_NoData
    assert arr_i.tolist() == [[0, 1, 1, const.Int16_NoData]]
    # Exact DOYs: NO cascading overwrite of 0->1->3->7!
    assert nd_d == const.Int16_NoData and arr_d.tolist() == [[1, 3, 3, const.Int16_NoData]]
    assert nd_q == 255 and arr_q.tolist() == [[1, 2, 1, 255]]


# ---------------------------------------------------------------------------
# 5. Degree Tiling & UTM Overlap QA Mosaicking (real gdal.Warp)
# ---------------------------------------------------------------------------

def test_hls_degree_tiling_overlap_qa_real_gdal(tmp_path):
    from awards.common import const
    from awards.composite.core.strategy import CompositeFrequency, MedianComposite
    from awards.postprocess.core.serial import _a_deg_tiling_comp_med_impl_direct

    # Tiny WGS84 tile bbox: [-100.005, 40.000] to [-100.000, 40.005] at 0.001 deg -> 5x5 pixels
    shp = _write_polygon_shp(tmp_path / "N40W100.shp", -100.005, 40.000, -100.000, 40.005, epsg=4326)

    # Create two overlapping UTM Zone 14N rasters covering that exact bbox (lon=-100 -> ~414600 E, lat=40 -> ~4428200 N)
    # Use a generous 40x40 grid at 50m covering [-100.01.. -99.99, 39.99..40.01]
    geos_utm = (413500.0, 50.0, 0.0, 4429500.0, 0.0, -50.0)
    # Tile A (T14TML): Clear QA=1 with value 2400, DOY 10
    # Tile B (T14TNL): HA QA=2 with value 8800, DOY 12 (MUST be discarded in favor of QA=1 without -32768 int16 narrowing!)
    b_a = _write_tif(tmp_path / "HLS.C30.T14TML.CF_1_Week.2022.02.Red.tif",
                     np.full((40, 40), 2400, dtype=np.int16), gdal_dtype=gdal.GDT_Int16, nodata=-9999,
                     geos=geos_utm, epsg=32614)
    d_a = _write_tif(tmp_path / "HLS.C30.T14TML.CF_1_Week.2022.02.MetaDoy-Red.tif",
                     np.full((40, 40), 10, dtype=np.int16), gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData,
                     geos=geos_utm, epsg=32614)
    q_a = _write_tif(tmp_path / "HLS.C30.T14TML.CF_1_Week.2022.02.MetaQa-Red.tif",
                     np.full((40, 40), 1, dtype=np.uint8), gdal_dtype=gdal.GDT_Byte, nodata=255,
                     geos=geos_utm, epsg=32614)

    b_b = _write_tif(tmp_path / "HLS.C30.T14TNL.CF_1_Week.2022.02.Red.tif",
                     np.full((40, 40), 8800, dtype=np.int16), gdal_dtype=gdal.GDT_Int16, nodata=-9999,
                     geos=geos_utm, epsg=32614)
    d_b = _write_tif(tmp_path / "HLS.C30.T14TNL.CF_1_Week.2022.02.MetaDoy-Red.tif",
                     np.full((40, 40), 12, dtype=np.int16), gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData,
                     geos=geos_utm, epsg=32614)
    q_b = _write_tif(tmp_path / "HLS.C30.T14TNL.CF_1_Week.2022.02.MetaQa-Red.tif",
                     np.full((40, 40), 2, dtype=np.uint8), gdal_dtype=gdal.GDT_Byte, nodata=255,
                     geos=geos_utm, epsg=32614)

    out_dir = tmp_path / "deg_out"
    out_val = str(out_dir / "HLS.C30.N40W100.CF_1_Week.2022.02.Red.tif")
    out_gran = str(out_dir / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaGranuleList-Red.txt")
    out_idx = str(out_dir / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaIdx-Red.tif")
    out_doy = str(out_dir / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaDoy-Red.tif")
    out_qa = str(out_dir / "HLS.C30.N40W100.CF_1_Week.2022.02.MetaQa-Red.tif")

    comp = MedianComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999])
    _a_deg_tiling_comp_med_impl_direct.do_tiling_with_meta_output(
        sat=const.Satellite.HLS,
        band_files=[b_a, b_b], doy_files=[d_a, d_b], qa_files=[q_a, q_b],
        tile_shp=shp, outfile=out_val, meta_granule=out_gran, meta_idx=out_idx,
        meta_doy=out_doy, meta_qa=out_qa, composite=comp, resolution=0.001, with_overwrite=True,
    )

    arr_v, nd_v, _, _ = _read_tif(out_val)
    arr_d, _, _, _ = _read_tif(out_doy)
    arr_q, _, _, _ = _read_tif(out_qa)

    assert arr_v.shape == (5, 5)
    assert nd_v == -9999
    # Every pixel MUST pick QA=1 tile (2400, DOY 10, QA=1) and NEVER contain -32768!
    assert np.all(arr_v == 2400)
    assert np.all(arr_d == 10)
    assert np.all(arr_q == 1)


# ---------------------------------------------------------------------------
# 6. Cross-Year Exact-DOY Gap Filling (QA State Machine + Missing Interval)
# ---------------------------------------------------------------------------

def test_hls_cross_year_exact_doy_gap_fill_real_gdal(tmp_path):
    from awards.common import const
    from awards.common.img import CompImg, LinearGapFillImgYearsQaSpace
    from awards.composite.core.strategy import Composite, CompositeFrequency, CompositeInterval
    from awards.postprocess.core.serial import _linear_gap_fill_years_qa_mem

    # Weekly intervals: 2021.52 (DOY 361), 2022.01 (DOY 4), 2022.02 (DOY 11), [2022.03 MISSING], 2022.04 (DOY 25)
    # Pixel 0: 2021.52 clear(1000,doy=360), 2022.01 HA(9999,doy=5), 2022.02 missing, 2022.04 clear(2000,doy=25)
    #   -> 2022.01 upgrades HA via clear neighbors (2021.52 doy=360 & 2022.04 doy=25, gap=30d, cur_doy=4 -> offset 9/30 -> 1300, QA=33)
    #   -> 2022.02 falls back to clear 2021.52 (doy=360) & 2022.04 (doy=25) without seeing corrupted doy=-1 from 2022.01!
    #      cur_doy = round(7 * 1.5) = 10 -> offset = (365-360+10)/30 = 15/30 -> 1500, QA=31!
    # Pixel 1: clear everywhere [500, 600, 700, 800] -> preserved unchanged
    geos = (-100.0, 0.00025, 0.0, 41.0, 0.0, -0.00025)
    specs = [
        (2021, 52, [1000, 500], [360, 360], [0, 0], [1, 1]),
        (2022, 1, [9999, 600], [5, 4], [0, 0], [2, 1]),
        (2022, 2, [-9999, 700], [-32768, 11], [-32768, 0], [0, 1]),
        # 2022.03 intentionally missing!
        (2022, 4, [2000, 800], [25, 25], [0, 0], [1, 1]),
    ]
    in_imgs, out_imgs = [], []
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    for yr, nth, vals, doys, idxs, qas in specs:
        stem = f"HLS.C30.N40W100.CF_1_Week.{yr}.{nth:02d}"
        bf = _write_tif(in_dir / f"{stem}.Red.tif", np.array([vals], dtype=np.int16),
                        gdal_dtype=gdal.GDT_Int16, nodata=-9999, geos=geos, epsg=4326)
        df_ = _write_tif(in_dir / f"{stem}.MetaDoy-Red.tif", np.array([doys], dtype=np.int16),
                         gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData, geos=geos, epsg=4326)
        ixf = _write_tif(in_dir / f"{stem}.MetaIdx-Red.tif", np.array([idxs], dtype=np.int16),
                         gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData, geos=geos, epsg=4326)
        qf = _write_tif(in_dir / f"{stem}.MetaQa-Red.tif", np.array([qas], dtype=np.uint8),
                        gdal_dtype=gdal.GDT_Byte, nodata=255, geos=geos, epsg=4326)
        gf = in_dir / f"{stem}.MetaGranuleList-Red.txt"
        gf.write_text("idx,utm\n0,14TNL\n")
        ci = CompositeInterval(yr, nth, CompositeFrequency.CF_1_Week)
        in_imgs.append(CompImg(ci, bf, ixf, df_, qf, str(gf)))
        out_imgs.append(CompImg(
            ci,
            str(out_dir / f"{stem}.Red.tif"),
            str(out_dir / f"{stem}.MetaIdx-Red.tif"),
            str(out_dir / f"{stem}.MetaDoy-Red.tif"),
            str(out_dir / f"{stem}.MetaQa-Red.tif"),
            str(out_dir / f"{stem}.MetaGranuleList-Red.txt"),
        ))

    comp = Composite(CompositeFrequency.CF_1_Week, invalid_data=[-9999])
    space = LinearGapFillImgYearsQaSpace(
        const.Satellite.HLS, comp, in_imgs,
        tgt_comp_intervals=[im.comp_intv for im in in_imgs],
    )
    _linear_gap_fill_years_qa_mem.do(space, out_imgs, with_overwrite=True)

    # Check 2022.01 (upgraded HA -> QA=33, MetaDoy=-1, val=1300)
    v01, _, _, _ = _read_tif(out_imgs[1].band_file)
    d01, _, _, _ = _read_tif(out_imgs[1].doy_file)
    q01, _, _, _ = _read_tif(out_imgs[1].qa_file)
    assert v01.tolist() == [[1300, 600]]
    assert d01.tolist() == [[-1, 4]]
    assert q01.tolist() == [[33, 1]]

    # Check 2022.02 (missing -> interpolated from clear 2021.52 & 2022.04, val=1500, QA=31, NO doy=-1 corruption!)
    v02, _, _, _ = _read_tif(out_imgs[2].band_file)
    d02, _, _, _ = _read_tif(out_imgs[2].doy_file)
    q02, _, _, _ = _read_tif(out_imgs[2].qa_file)
    assert v02.tolist() == [[1500, 700]]
    assert d02.tolist() == [[-1, 11]]
    assert q02.tolist() == [[31, 1]]

    # Boundary intervals copied intact
    v52, _, _, _ = _read_tif(out_imgs[0].band_file)
    v04, _, _, _ = _read_tif(out_imgs[3].band_file)
    assert v52.tolist() == [[1000, 500]]
    assert v04.tolist() == [[2000, 800]]


# ---------------------------------------------------------------------------
# 7. All 12 Vegetation Indices via real gdal_calc.py + cal_*_by_arr helpers
# ---------------------------------------------------------------------------

def test_all_12_vegetation_indices_real_gdal_calc(tmp_path):
    from awards.common import const
    from awards.common.gdal_func import ImgBasicInfo
    from awards.common.img import S2BandImgSpace
    from awards.vi import vi_common

    # 5 pixels testing every planted trap:
    #   px 0: Red=256, NIR=256 (256*256 == 0 mod 65536 int16 overflow! NDVI==0!)
    #   px 1: Bright soil Blue=3000, Red=6000, NIR=7000 (6*6000 overflows int16 in EVI!)
    #   px 2: Healthy veg Blue=500, Green=1000, Red=1000, RE1=1000, RE2=3000, RE3=5000, NIR=5000, SWIR1=2000, SWIR2=1000
    #         -> REP = 705 + 35*(((5000+1000)/2 - 1000)/(3000-1000)) = 740 nm!
    #   px 3: Zero denom for REP (RE1 == RE2 == 2000) -> REP MUST be -32768 (NOT 705!)
    #   px 4: All NoData (-9999) -> MUST be -32768 for every VI!
    bands_data = {
        "blue":  [500,  3000, 500,  500,  -9999],
        "green": [500,  4000, 1000, 1000, -9999],
        "red":   [256,  6000, 1000, 1000, -9999],
        "re1":   [256,  5000, 1000, 2000, -9999],
        "re2":   [512,  5500, 3000, 2000, -9999],
        "re3":   [1024, 6500, 5000, 4000, -9999],
        "nir":   [256,  7000, 5000, 4000, -9999],
        "nnir":  [256,  7000, 5000, 4000, -9999],
        "swir1": [512,  4000, 2000, 2000, -9999],
        "swir2": [256,  3000, 1000, 1000, -9999],
    }
    paths = {}
    for name, vals in bands_data.items():
        paths[name] = _write_tif(
            tmp_path / f"{name}.tif",
            np.array([vals], dtype=np.int16),
            gdal_dtype=gdal.GDT_Int16,
            nodata=-9999,
        )

    space = S2BandImgSpace(
        blue=paths["blue"], green=paths["green"], red=paths["red"],
        re1=paths["re1"], re2=paths["re2"], re3=paths["re3"],
        nir=paths["nir"], nnir=paths["nnir"], swir1=paths["swir1"], swir2=paths["swir2"],
    )
    out_vi = tmp_path / "vi"
    out_vi.mkdir()
    ok = vi_common.cal_vi(space, const.ALL_VI_BAND_LIST, str(out_vi), "T.", with_overwrite=True)
    assert ok

    # Check every one of the 12 VIs exists, is GDT_Int16 with nodata=-32768, and masks px 4
    for vi in const.ALL_VI_BAND_LIST:
        arr, nd, dt, _ = _read_tif(out_vi / f"T.{vi}.tif")
        assert dt == gdal.GDT_Int16 and nd == const.Int16_NoData, f"{vi}: dt={dt}, nd={nd}"
        assert arr[0, 4] == const.Int16_NoData, f"{vi} failed to mask NoData px 4"

    ndvi, _, _, _ = _read_tif(out_vi / "T.NDVI.tif")
    assert ndvi[0, 0] == 0  # 256==256 -> 0 (not overflowed/masked!)
    assert ndvi[0, 2] == round((5000 - 1000) / (5000 + 1000) * 10000)  # 6667

    evi, _, _, _ = _read_tif(out_vi / "T.EVI.tif")
    # Bright soil px 1: Blue=0.3, Red=0.6, NIR=0.7 -> 2.5*(0.7-0.6)/(0.7 + 6*0.6 - 7.5*0.3 + 1) = 0.25/3.05 = 0.081967 -> 820
    assert evi[0, 1] == 820  # (NOT -714 from 6*6000 int16 wrap!)

    rep, _, _, _ = _read_tif(out_vi / "T.REP.tif")
    assert rep[0, 2] == 740  # Frampton (2013) RE2 - RE1 = 3000 - 1000
    assert rep[0, 3] == const.Int16_NoData  # zero denom -> NoData (NOT 705!)

    nirv, _, _, _ = _read_tif(out_vi / "T.NIRv.tif")
    assert nirv[0, 2] == round(((5000 - 1000) / (5000 + 1000)) * 0.5 * 10000)  # 3333

    # Also verify all 5 cal_*_by_arr helpers write real Int16 GeoTIFFs without TypeError!
    info = ImgBasicInfo(paths["red"])
    r_arr = np.array(bands_data["red"], dtype=np.int16)
    b_arr = np.array(bands_data["blue"], dtype=np.int16)
    n_arr = np.array(bands_data["nir"], dtype=np.int16)
    s1_arr = np.array(bands_data["swir1"], dtype=np.int16)
    s2_arr = np.array(bands_data["swir2"], dtype=np.int16)

    vi_common.cal_ndvi_by_arr(info, r_arr, n_arr, str(out_vi / "arr_NDVI.tif"), with_overwrite=True)
    vi_common.cal_evi_by_arr(info, b_arr, r_arr, n_arr, str(out_vi / "arr_EVI.tif"), with_overwrite=True)
    vi_common.cal_nirv_by_arr(info, r_arr, n_arr, str(out_vi / "arr_NIRv.tif"), with_overwrite=True)
    vi_common.cal_ndwi_by_arr(info, n_arr, s1_arr, str(out_vi / "arr_NDWI.tif"), with_overwrite=True)
    vi_common.cal_swsw_by_arr(info, s1_arr, s2_arr, str(out_vi / "arr_SWSW.tif"), with_overwrite=True)

    assert _read_tif(out_vi / "arr_EVI.tif")[0][0, 1] == 820
    assert _read_tif(out_vi / "arr_NIRv.tif")[0][0, 2] == 3333
    assert _read_tif(out_vi / "arr_NDVI.tif")[0][0, 4] == const.Int16_NoData


# ---------------------------------------------------------------------------
# 8. 54-Feature Temporal & VI-Ranked Metrics (HLS Int16 & S2 UInt16 SR)
# ---------------------------------------------------------------------------

def test_temporal_metrics_54_features_hls_and_s2_real_gdal(tmp_path):
    from awards.common import const
    from awards.metrics.hls import metrics_all as hls_metrics_all
    from awards.metrics.s2 import metrics_all as s2_metrics_all

    # 7x9 raster (non-divisible by batch_size=4!) across 5 dates
    H, W = 7, 9
    geos = (-100.0, 0.00025, 0.0, 41.0, 0.0, -0.00025)
    nd_vi = const.Int16_NoData

    # Build 5 dates of VI and SR with planted edge cases:
    #   (0,0): VI has 0 values [0, 1000, 2000, 3000, 4000] -> 0 MUST be preserved!
    #   (0,1): ONLY 1 valid VI obs at t=2 (VI=600, SR=777) -> p50.NDVI == 777, std == 0 (NOT -32768!)
    #   (0,2): All 5 VI tied at 500, SR=[100,200,300,400,500] -> av2575.NDVI == 300!
    #   (0,3): Descending VI [900,700,500,300,100], ascending SR [100,200,300,400,500] -> ampsmaxsmin.NDVI == -200 (negative!)
    #   (0,4): All-NoData VI, valid SR -> VI-ranked outputs MUST be -32768 (NO OOB garbage!)
    hls_in = tmp_path / "hls_in" / "2022" / "N40W100" / "CF_1_Week"
    s2_in = tmp_path / "s2_in" / "N40W100" / "10d.10m" / "2022"
    for t in range(5):
        vi_arr = np.full((H, W), 1000 * (t + 1), dtype=np.int16)
        sr_hls = np.full((H, W), 2000 + 200 * t, dtype=np.int16)
        sr_s2 = np.full((H, W), 2000 + 200 * t, dtype=np.uint16)

        vi_arr[0, 0] = 1000 * t  # includes 0 at t=0!
        vi_arr[0, 1] = 600 if t == 2 else nd_vi
        sr_hls[0, 1] = 777 if t == 2 else 111 * (t + 1)
        sr_s2[0, 1] = 777 if t == 2 else 111 * (t + 1)

        vi_arr[0, 2] = 500
        sr_hls[0, 2] = 100 * (t + 1)
        sr_s2[0, 2] = 100 * (t + 1)

        vi_arr[0, 3] = 900 - 200 * t
        sr_hls[0, 3] = 100 * (t + 1)
        sr_s2[0, 3] = 100 * (t + 1)

        vi_arr[0, 4] = nd_vi

        nth = t + 1
        _write_tif(hls_in / f"HLS.C30.N40W100.CF_1_Week.2022.{nth:02d}.NDVI.tif",
                   vi_arr, gdal_dtype=gdal.GDT_Int16, nodata=nd_vi, geos=geos, epsg=4326)
        _write_tif(hls_in / f"HLS.C30.N40W100.CF_1_Week.2022.{nth:02d}.Red.tif",
                   sr_hls, gdal_dtype=gdal.GDT_Int16, nodata=-9999, geos=geos, epsg=4326)

        _write_tif(s2_in / f"S2.N40W100.CF_10_Day.10m.2022.{nth:02d}.NBAR_NDVI.tif",
                   vi_arr, gdal_dtype=gdal.GDT_Int16, nodata=nd_vi, geos=geos, epsg=4326)
        _write_tif(s2_in / f"S2.N40W100.CF_10_Day.10m.2022.{nth:02d}.NBAR_B08.tif",
                   sr_s2, gdal_dtype=gdal.GDT_UInt16, nodata=0, geos=geos, epsg=4326)

    hls_out = tmp_path / "hls_met"
    hls_metrics_all.do(
        indir=str(tmp_path / "hls_in"), deg_tile="N40W100", band_list=["Red"], vi_band="NDVI",
        nodata=-9999, frequency="1w", outdir=str(hls_out),
        start_year_nth="2022.01", end_year_nth="2022.05",
        batch_size_in_height=4, batch_size_in_width=4, with_overwrite=True,
    )

    hls_met_dir = hls_out / "2022.01-2022.05" / "N40W100" / "CF_1_Week"
    # Verify exact HLS outputs on disk
    ndvi_p10 = _read_tif(hls_met_dir / "HLS.C30.N40W100.CF_1_Week.2022.01-2022.05.NDVI.p10.tif")[0]
    assert ndvi_p10[0, 0] == 0  # 0 preserved!
    red_p50_vi = _read_tif(hls_met_dir / "HLS.C30.N40W100.CF_1_Week.2022.01-2022.05.Red.p50.NDVI.tif")[0]
    red_std_vi = _read_tif(hls_met_dir / "HLS.C30.N40W100.CF_1_Week.2022.01-2022.05.Red.std2575.NDVI.tif")[0]
    red_av_vi = _read_tif(hls_met_dir / "HLS.C30.N40W100.CF_1_Week.2022.01-2022.05.Red.av2575.NDVI.tif")[0]
    red_amp_vi = _read_tif(hls_met_dir / "HLS.C30.N40W100.CF_1_Week.2022.01-2022.05.Red.ampsmaxsmin.NDVI.tif")[0]
    assert red_p50_vi[0, 1] == 777
    assert red_std_vi[0, 1] == 0  # single-obs std == 0 (NOT -32768!)
    assert red_av_vi[0, 2] == 300  # tied VI span intact
    assert red_amp_vi[0, 3] == -200  # signed negative amplitude
    assert red_p50_vi[0, 4] == nd_vi  # all-NoData VI -> -32768

    # Verify S2 UInt16 SR -> signed Int16 metrics with negative amplitude intact
    s2_out = tmp_path / "s2_met"
    s2_metrics_all.do(
        indir=str(tmp_path / "s2_in"), deg_tile="N40W100", band_list=["NBAR_B08"], vi_band="NBAR_NDVI",
        nodata=0, frequency="10d", outdir=str(s2_out),
        start_year_nth="2022.01", end_year_nth="2022.05",
        batch_size_in_height=4, batch_size_in_width=4, with_overwrite=True,
    )
    s2_met_dir = s2_out / "2022.01-2022.05" / "N40W100" / "CF_10_Day"
    b08_amp, b08_nd, b08_dt, _ = _read_tif(
        s2_met_dir / "S2.N40W100.CF_10_Day.2022.01-2022.05.NBAR_B08.ampsmaxsmin.NBAR_NDVI.tif"
    )
    assert b08_dt == gdal.GDT_Int16 and b08_nd == nd_vi
    assert b08_amp[0, 3] == -200
    assert b08_amp[0, 4] == nd_vi


# ---------------------------------------------------------------------------
# 9. Crop Classification ML Pipeline End-to-End (Steps 01 -> 02 -> 03 -> 04)
# ---------------------------------------------------------------------------

def test_crop_ml_pipeline_steps_01_to_04_real_gdal(tmp_path):
    from awards.common import const
    from awards.ml.agg import mpi_aggregate
    from awards.ml.rf import gen_random_pixels, mpi_predict, prob_to_class_with_mask, train
    from awards.ml.rf.core.basic import RFModelParam
    from awards.ml.rf.core.rf_img import RfMetMultiDirImgSpace

    # Create a 20x20 synthetic tile with 3 cleanly separable regions + all-NoData border row 19:
    #   rows 0..6:  Corn (f1 ~ 8000, f2 ~ 1000) -> tgt_corn=1, tgt_soy=0
    #   rows 7..13: Soy  (f1 ~ 1000, f2 ~ 8000) -> tgt_corn=0, tgt_soy=1
    #   rows 14..18: Other (f1 ~ 1000, f2 ~ 1000) -> tgt_corn=0, tgt_soy=0
    #   row 19: All-NoData (-32768) -> MUST stay 255 through Steps 03 & 04!
    H, W = 20, 20
    geos = (-100.0, 0.001, 0.0, 41.0, 0.0, -0.001)
    rng = np.random.default_rng(42)

    f1 = np.zeros((H, W), dtype=np.int16)
    f2 = np.zeros((H, W), dtype=np.int16)
    f1[:7, :] = rng.integers(7500, 8500, size=(7, W))
    f2[:7, :] = rng.integers(800, 1200, size=(7, W))
    f1[7:14, :] = rng.integers(800, 1200, size=(7, W))
    f2[7:14, :] = rng.integers(7500, 8500, size=(7, W))
    f1[14:19, :] = rng.integers(800, 1200, size=(5, W))
    f2[14:19, :] = rng.integers(800, 1200, size=(5, W))
    f1[19, :] = const.Int16_NoData
    f2[19, :] = const.Int16_NoData

    met_dir = tmp_path / "met"
    _write_tif(met_dir / "S2.N40W100.CF_10_Day.10m.2022.13-30.NBAR_B08.p50.tif",
               f1, gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData, geos=geos, epsg=4326)
    _write_tif(met_dir / "S2.N40W100.CF_10_Day.10m.2022.13-30.NBAR_B11.p50.tif",
               f2, gdal_dtype=gdal.GDT_Int16, nodata=const.Int16_NoData, geos=geos, epsg=4326)

    tgt_corn = np.zeros((H, W), dtype=np.uint8)
    tgt_corn[:7, :] = 1
    tgt_corn[19, :] = 255
    tgt_soy = np.zeros((H, W), dtype=np.uint8)
    tgt_soy[7:14, :] = 1
    tgt_soy[19, :] = 255

    corn_tgt_tif = _write_tif(tmp_path / "tgt_corn.tif", tgt_corn, gdal_dtype=gdal.GDT_Byte, nodata=255, geos=geos, epsg=4326)
    soy_tgt_tif = _write_tif(tmp_path / "tgt_soy.tif", tgt_soy, gdal_dtype=gdal.GDT_Byte, nodata=255, geos=geos, epsg=4326)

    conf_ini = tmp_path / "feat.ini"
    conf_ini.write_text("[met]\nfeatures =\n    NBAR_B08.p50\n    NBAR_B11.p50\n\n[train]\nfeatures =\n    NBAR_B08.p50\n    NBAR_B11.p50\n")

    # Step 01: Extract training pixels (verify exact coordinate integrity!)
    corn_csv = str(tmp_path / "train" / "corn.csv")
    soy_csv = str(tmp_path / "train" / "soy.csv")
    gen_random_pixels.do(
        tile="N40W100", indir_met=str(met_dir), conf=str(conf_ini),
        tgt_file=corn_tgt_tif, pos_pct=0.8, neg_pct=0.5, out_csv=corn_csv,
        out_sample_tif=str(tmp_path / "train" / "corn_sample.tif"),
        year=2022, tgt_class="corn", with_tif=True, out_nodata=const.Int16_NoData, tgt_code=1,
    )
    gen_random_pixels.do(
        tile="N40W100", indir_met=str(met_dir), conf=str(conf_ini),
        tgt_file=soy_tgt_tif, pos_pct=0.8, neg_pct=0.5, out_csv=soy_csv,
        out_sample_tif=str(tmp_path / "train" / "soy_sample.tif"),
        year=2022, tgt_class="soy", with_tif=True, out_nodata=const.Int16_NoData, tgt_code=1,
    )

    df_corn = pd.read_csv(corn_csv)
    # Every positive Corn sample MUST have idx_row in 0..6 (proves original idx -> row/col fix!)
    pos_rows = df_corn[df_corn[const.COL_TGT] == 1]["idx_row"]
    assert len(pos_rows) > 0 and pos_rows.max() <= 6
    neg_rows = df_corn[df_corn[const.COL_TGT] == 0]["idx_row"]
    assert len(neg_rows) > 0 and neg_rows.min() >= 7

    # Step 02: Train binary RF models for Corn & Soy
    model_dir = tmp_path / "models"
    param = RFModelParam(max_depth=6, max_features="sqrt", min_samples_leaf=2, min_samples_split=2, n_estimators=20, n_jobs=1)
    train.do(corn_csv, "corn", str(model_dir), str(conf_ini), random_state=42, model_param=param, with_overwrite=True)
    train.do(soy_csv, "soy", str(model_dir), str(conf_ini), random_state=42, model_param=param, with_overwrite=True)

    # Step 03: Predict with prob + prob_se + chunk_mode
    from awards.util import rf_util
    pred_dir = tmp_path / "pred"
    rf_space = RfMetMultiDirImgSpace("N40W100", {rf_util.STR_MET: str(met_dir)}, str(conf_ini), with_dem=False)
    for crop in ("corn", "soy"):
        mpi_predict.do(
            rf_space, str(model_dir / f"{crop}.model"), str(pred_dir / f"{crop}.pred.tif"), str(conf_ini),
            is_chunk_mode=True, memory_limit_mb=1,
            batch_size_in_height=7, batch_size_in_width=7,
            with_prob=True, prob_out_tif=str(pred_dir / f"{crop}.prob.tif"),
            with_prob_se=True, prob_se_out_tif=str(pred_dir / f"{crop}.prob_se.tif"),
            with_overwrite=True, n_jobs=1,
        )

    corn_prob, nd_p, dt_p, _ = _read_tif(pred_dir / "corn.prob.tif")
    assert dt_p == gdal.GDT_Byte and nd_p == 255
    assert np.all(corn_prob[19, :] == 255)  # All-NoData row preserved as 255!
    assert corn_prob[2, 2] >= 80 and corn_prob[10, 2] <= 20

    # Step 04: Aggregate Corn (1) & Soy (2) + threshold to final class map
    agg_dir = tmp_path / "agg"
    agg_yml = tmp_path / "agg.yml"
    agg_yml.write_text(f"""tile: N40W100
binary_class:
  - idx: 1
    name: corn
    prob_file: {pred_dir / 'corn.prob.tif'}
    prob_se_file: {pred_dir / 'corn.prob_se.tif'}
  - idx: 2
    name: soy
    prob_file: {pred_dir / 'soy.prob.tif'}
    prob_se_file: {pred_dir / 'soy.prob_se.tif'}
aggregate_class:
  mask_file: {agg_dir / 'agg.mask.tif'}
  prob_file: {agg_dir / 'agg.prob.tif'}
  prob_se_file: {agg_dir / 'agg.prob_se.tif'}
""")
    mpi_aggregate.do(str(agg_yml), is_chunk_mode=True, memory_limit_mb=1,
                     batch_size_in_height=7, batch_size_in_width=7, with_overwrite=True)

    final_pred = str(agg_dir / "agg.pred.tif")
    prob_to_class_with_mask.do(
        str(agg_dir / "agg.prob.tif"), str(agg_dir / "agg.mask.tif"), final_pred,
        class_ids=[1, 2], prob_thresholds=[50, 50], with_overwrite=True,
    )

    arr_cls, nd_cls, dt_cls, _ = _read_tif(final_pred)
    assert dt_cls == gdal.GDT_Byte and nd_cls == 255
    assert np.all(arr_cls[:7, :] == 1)    # Corn
    assert np.all(arr_cls[7:14, :] == 2)  # Soy
    assert np.all(arr_cls[14:19, :] == 0) # Other (low prob)
    assert np.all(arr_cls[19, :] == 255)  # NoData preserved!


# ---------------------------------------------------------------------------
# 10. COG & STAC Export Notebook Helpers (real rasterio)
# ---------------------------------------------------------------------------

def test_cog_and_stac_export_real_rasterio(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.shutil import copy as raster_copy

    nb = json.loads((REPO_ROOT / "jupyter" / "GeoTIFF_COG_STAC_Export.ipynb").read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ns = {
        "re": re, "datetime": datetime, "timezone": timezone,
        "monthrange": monthrange, "timedelta": timedelta, "Path": Path,
        "rasterio": rasterio, "raster_copy": raster_copy,
        "skip_existing": False, "validate_cogs": False, "have_cog_validator": False,
        "compression": "ZSTD", "blocksize": 128,
    }
    # Exec cell 3 (NAME_RE, parse_awards_name, awards_interval) up to `paths = sorted(`
    c3 = code_cells[1]
    exec(c3[:c3.index("paths = sorted(")], ns)
    # Exec cell 5 (is_discrete, convert_to_cog) up to `results, failures =`
    c5 = code_cells[2]
    exec(c5[c5.index("def is_discrete"):c5.index("results, failures =")], ns)

    # Verify discrete detection & exact AWARDS interval parsing on daily 3-digit + weekly + dekad files
    assert ns["is_discrete"]("MetaQa-Red") is True
    assert ns["is_discrete"]("CldMsk") is True
    assert ns["is_discrete"]("Red") is False

    s_dek, e_dek = ns["awards_interval"](2022, "CF_10_Day", 2)
    assert (s_dek.month, s_dek.day) == (1, 11) and (e_dek.month, e_dek.day) == (1, 20)
    s_day, e_day = ns["awards_interval"](2024, "CF_1_Day", 250)
    assert s_day == datetime(2024, 9, 6, 0, 0, 0, tzinfo=timezone.utc)
    assert e_day == datetime(2024, 9, 6, 23, 59, 59, tzinfo=timezone.utc)

    # Write a real GeoTIFF, convert to a real ZSTD COG via notebook's convert_to_cog, and verify on disk
    tif_path = Path(_write_tif(
        tmp_path / "HLS.N40W100.CF_1_Day.30m.2024.250.MetaQa-Red.tif",
        np.full((32, 32), 1, dtype=np.uint8),
        gdal_dtype=gdal.GDT_Byte, nodata=255,
        geos=(-100.0, 0.00025, 0.0, 41.0, 0.0, -0.00025), epsg=4326,
    ))
    parsed = ns["parse_awards_name"](tif_path)
    assert parsed is not None and parsed["period"] == 250 and parsed["asset"] == "MetaQa-Red"
    cog_path = tmp_path / "out_cog.tif"
    status = ns["convert_to_cog"](tif_path, cog_path, parsed["asset"])
    assert status == "converted" and cog_path.exists()
    with rasterio.open(cog_path) as src:
        assert src.shape == (32, 32)
        assert src.crs.to_epsg() == 4326
        assert src.nodata == 255
        assert np.all(src.read(1) == 1)
