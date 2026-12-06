from __future__ import annotations

import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from osgeo import gdal, ogr, osr
from rasterio.transform import Affine
from rasterio.windows import Window

gdal.UseExceptions()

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


def _write_gtiff(
    path: Path,
    arr: np.ndarray,
    *,
    geos: tuple[float, float, float, float, float, float],
    epsg: int,
    gdal_dtype: int,
    nodata: int | float | None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, 1, gdal_dtype, options=["COMPRESS=LZW", "TILED=YES"])
    ds.SetGeoTransform(geos)
    ds.SetProjection(_wkt(epsg))
    b = ds.GetRasterBand(1)
    b.WriteArray(arr)
    if nodata is not None:
        b.SetNoDataValue(float(nodata))
    ds.FlushCache()
    ds = None
    return path


def _write_poly_shp(path: Path, coords: list[tuple[float, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if path.exists():
        drv.DeleteDataSource(str(path))
    ds = drv.CreateDataSource(str(path))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    lyr = ds.CreateLayer("poly", srs, ogr.wkbPolygon)
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in coords:
        ring.AddPoint(x, y)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetGeometry(poly)
    lyr.CreateFeature(feat)
    feat = ds = None
    return path


def test_device_helpers_and_flat_yaml(tmp_path, monkeypatch):
    from awards.common import yml_logging
    from awards.compute.device import default_cache_dir, load_run_yaml, maybe_compile, resolve_device

    assert default_cache_dir(tmp_path / "explicit") == tmp_path / "explicit"
    monkeypatch.setenv("AWARDS_CACHE_DIR", str(tmp_path / "from_env"))
    assert default_cache_dir() == tmp_path / "from_env"
    monkeypatch.delenv("AWARDS_CACHE_DIR", raising=False)
    assert default_cache_dir() == Path.home() / ".cache" / "awards"

    yml = tmp_path / "run.yaml"
    yml.write_text("tiles:\n  - N40W100\nstart: '2022.01'\nend: '2022.52'\ndevice: cpu\ncompile_mode: default\n")
    # Explicit None override clears YAML key when override value is None
    cfg = load_run_yaml(yml, overrides={"device": "auto", "compile_mode": None, "frequency": "1w"})
    assert cfg == {
        "tiles": ["N40W100"],
        "start": "2022.01",
        "end": "2022.52",
        "device": "auto",
        "compile_mode": None,
        "frequency": "1w",
    }
    with pytest.raises(FileNotFoundError):
        load_run_yaml(tmp_path / "missing.yaml")

    bad_yml = tmp_path / "bad_keys.yaml"
    bad_yml.write_text("123: bad\n")
    with pytest.raises(ValueError, match="must be strings"):
        load_run_yaml(bad_yml)

    dev_cpu = resolve_device("cpu")
    assert dev_cpu == torch.device("cpu")
    assert resolve_device(dev_cpu) == dev_cpu
    auto_dev = resolve_device("auto")
    assert auto_dev.type in ("cpu", "cuda", "mps")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
    else:
        with pytest.raises(RuntimeError, match="CUDA device index"):
            resolve_device("cuda:99")

    def add_one(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    assert maybe_compile(add_one, compile_mode=None, device="cpu") is add_one
    monkeypatch.setenv("AWARDS_DISABLE_COMPILE", "TRUE")
    assert maybe_compile(add_one, compile_mode="default", device="cpu") is add_one
    monkeypatch.setenv("AWARDS_DISABLE_COMPILE", "0")
    compiled_fn = maybe_compile(add_one, compile_mode="default", device="cpu")
    assert compiled_fn is not add_one
    monkeypatch.delenv("AWARDS_DISABLE_COMPILE", raising=False)

    x = torch.tensor([1, 2, 3], dtype=torch.int16)
    assert torch.equal(compiled_fn(x), torch.tensor([2, 3, 4], dtype=torch.int16))
    assert torch.equal(compiled_fn(x + 10), torch.tensor([12, 13, 14], dtype=torch.int16))

    def boom(v: torch.Tensor) -> torch.Tensor:
        raise ValueError("intentional inner failure")

    wrapped_boom = maybe_compile(boom, compile_mode="default", device="cpu")
    with pytest.raises(ValueError, match="intentional inner failure"):
        wrapped_boom(x)

    logging_yaml = REPO_ROOT / "src" / "awards" / "config" / "logging.yaml"
    assert logging_yaml.is_file()
    yml_logging.setup_logging()


def test_local_discovery_hls_and_s2(tmp_path):
    from awards.io import discover_local_hls, discover_local_s2, normalize_mgrs_tile

    assert normalize_mgrs_tile("t14tnl") == "14TNL"
    for bad_tile in ("BADTILE", "00TNL", "61TNL", "14INL", "14ONL"):
        with pytest.raises(ValueError):
            normalize_mgrs_tile(bad_tile)

    hls_root = tmp_path / "hls"
    g1 = hls_root / "L30" / "2022" / "14" / "T" / "N" / "L" / "HLS.L30.T14TNL.2022005T170000.v2.0"
    g2 = hls_root / "S30" / "2022" / "14" / "T" / "M" / "L" / "HLS.S30.T14TML.2022001T170000.v2.0"
    g1.mkdir(parents=True)
    g2.mkdir(parents=True)
    (g1 / f"{g1.name}.B04.tif").write_bytes(b"")
    (g1 / f"{g1.name}.Fmask.tif").write_bytes(b"")
    (g2 / f"{g2.name}.B04.tif").write_bytes(b"")

    all_hls = discover_local_hls(hls_root)
    assert [r.scene_id for r in all_hls] == [g2.name, g1.name]
    only_tnl = discover_local_hls(hls_root, tiles=["T14TNL"], years=[2022], sensors=["L30"])
    assert len(only_tnl) == 1 and only_tnl[0].assets["B04"].endswith(".B04.tif")

    s2_root = tmp_path / "s2"
    safe_n4 = s2_root / "S2A_MSIL2A_20220505T170000_N0400_R126_T14TNL_20220505T210000.SAFE"
    safe_n2 = s2_root / "S2B_MSIL2A_20210505T170000_N0214_R126_T14TNL_20210505T210000.SAFE"
    safe_empty = s2_root / "S2A_MSIL2A_20220601T170000_N0400_R126_T14TNL_20220601T210000.SAFE"
    (safe_empty / "GRANULE").mkdir(parents=True)

    for safe in (safe_n4, safe_n2):
        gdir = safe / "GRANULE" / "L2A_T14TNL_A000001_20220505T170000"
        (gdir / "IMG_DATA" / "R10m").mkdir(parents=True)
        (gdir / "IMG_DATA" / "R20m").mkdir(parents=True)
        (safe / "MTD_MSIL2A.xml").write_text("<xml/>")
        (gdir / "MTD_TL.xml").write_text("<xml/>")
        (gdir / "IMG_DATA" / "R10m" / "T14TNL_20220505T170000_B04_10m.jp2").write_bytes(b"")
        (gdir / "IMG_DATA" / "R20m" / "T14TNL_20220505T170000_B04_20m.jp2").write_bytes(b"")
        (gdir / "IMG_DATA" / "R20m" / "T14TNL_20220505T170000_SCL_20m.jp2").write_bytes(b"")

    s2_recs = discover_local_s2(s2_root, tiles=["14TNL"])
    assert len(s2_recs) == 2
    assert s2_recs[0].properties["baseline"] == "N0214"
    assert s2_recs[1].properties["baseline"] == "N0400"
    assert s2_recs[1].assets["B04"].endswith("_B04_10m.jp2")
    assert s2_recs[1].assets["SCL"].endswith("_SCL_20m.jp2")
    assert "MTD_MSIL2A" in s2_recs[1].assets
    assert "granule_dir" in s2_recs[1].properties


def test_threaded_reader_and_multiband_zstd_cog_writer(tmp_path):
    from awards.io import (
        CogWriteTask,
        RasterGrid,
        inspect_raster,
        is_discrete_layer,
        is_metadata_layer,
        pack_geotiffs_to_multiband_cog,
        read_multiband_cog,
        read_raster_stack,
        read_raster_window,
        write_cog,
        write_cog_from_grid,
        write_cogs_parallel,
    )

    try:
        from rio_cogeo.cogeo import cog_validate
        has_rio_cogeo = True
    except ImportError:
        has_rio_cogeo = False

    assert is_discrete_layer("MetaDoy-Red") and is_metadata_layer("MetaDoy-Red")
    assert is_discrete_layer("ValidObs") and is_metadata_layer("ValidObs")
    assert is_discrete_layer("corn.agg.mask") and not is_metadata_layer("corn.agg.mask")
    assert is_discrete_layer("pred") and not is_discrete_layer("pred_prob")
    assert not is_discrete_layer("NBAR_B08")
    assert not is_discrete_layer("NDVI")

    # Verify rotated RasterGrid.bounds works across affine 2.x/3.x
    rot_tf = Affine(0.0, 1.0, 10.0, 1.0, 0.0, 20.0)
    rot_grid = RasterGrid(width=4, height=3, count=1, dtype="int16", nodata=-9999, transform=rot_tf, crs_wkt=_wkt(4326), epsg=4326)
    assert rot_grid.bounds == pytest.approx((10.0, 20.0, 13.0, 24.0))

    H, W = 1024, 1024
    transform = Affine.translation(-100.0, 41.0) * Affine.scale(0.0005, -0.0005)

    with pytest.raises(ValueError):
        write_cog(tmp_path / "bad.tif", np.zeros((8, 8), dtype=np.int16), transform=transform, crs=4326, blocksize=300)
    with pytest.raises(ValueError):
        write_cog(tmp_path / "bad.tif", np.zeros((8, 8), dtype=np.int16), transform=transform, crs=4326, zstd_level=99)
    with pytest.raises(ValueError):
        write_cog(tmp_path / "bad.tif", np.zeros((8, 8), dtype=np.int16), transform=transform, crs=4326, overview_resampling="BOGUS")
    # Reject heterogeneous per-band nodata (prevents .aux.xml sidecar leak and band-2 NoData loss)
    with pytest.raises(ValueError, match="shared NoData"):
        write_cog(
            tmp_path / "mixed_nd.tif",
            np.zeros((2, 16, 16), dtype=np.int16),
            transform=transform,
            crs=4326,
            nodata=[-9999, -32768],
            blocksize=64,
        )
    # Reject bool CRS and accept numpy integer EPSG
    with pytest.raises(ValueError):
        write_cog(tmp_path / "bool_crs.tif", np.zeros((16, 16), dtype=np.int16), transform=transform, crs=True, blocksize=64)  # type: ignore[arg-type]

    yy, xx = np.indices((H, W))
    checker = np.where((yy + xx) % 2 == 0, 1000, 3000).astype(np.int16)
    band_nir = np.full((H, W), 5200, dtype=np.int16)
    band_nir[:16, :16] = -9999
    tensor_in = torch.from_numpy(np.stack([checker, band_nir], axis=0))

    cont_cog = write_cog(
        tmp_path / "continuous.cog.tif",
        tensor_in,
        transform=transform,
        crs="EPSG:4326",
        nodata=-9999,
        band_names=["Red", "Nir"],
        compress="ZSTD",
        zstd_level=3,
        blocksize=256,
        validate_cog=has_rio_cogeo,
        tags={"AWARDS_TEST": "ok"},
    )
    # File permissions must NOT be restricted to 0o600
    assert (cont_cog.stat().st_mode & 0o444) == 0o444
    if has_rio_cogeo:
        ok, errs, _ = cog_validate(str(cont_cog), strict=False)
        assert ok, f"Continuous COG failed rio-cogeo validation: {errs}"

    with rasterio.open(cont_cog) as ds:
        assert ds.compression.name.upper() == "ZSTD"
        assert ds.block_shapes == [(256, 256), (256, 256)]
        assert ds.descriptions == ("Red", "Nir")
        assert ds.nodata == -9999
        assert ds.tags().get("AWARDS_TEST") == "ok"
        ovrs = ds.overviews(1)
        assert len(ovrs) >= 2
        ovr_arr = ds.read(1, out_shape=(H // ovrs[0], W // ovrs[0]))
        assert abs(int(ovr_arr[10, 10]) - 2000) <= 2

    qa_arr = np.where((yy + xx) % 2 == 0, 1, 2).astype(np.uint8)
    qa_arr[:8, :8] = 255
    disc_cog = write_cog(
        tmp_path / "discrete.cog.tif",
        qa_arr,
        transform=transform,
        crs=np.int64(4326),
        nodata=255,
        band_names=["MetaQa-Red"],
        blocksize=256,
        validate_cog=has_rio_cogeo,
    )
    if has_rio_cogeo:
        ok_d, errs_d, _ = cog_validate(str(disc_cog), strict=False)
        assert ok_d, f"Discrete COG failed rio-cogeo validation: {errs_d}"
    with rasterio.open(disc_cog) as ds:
        assert ds.crs.to_epsg() == 4326
        ovrs = ds.overviews(1)
        assert len(ovrs) >= 2
        ovr_qa = ds.read(1, out_shape=(H // ovrs[0], W // ovrs[0]))
        assert set(np.unique(ovr_qa).tolist()).issubset({1, 2, 255})

    mtime_before = cont_cog.stat().st_mtime_ns
    write_cog(
        cont_cog, tensor_in, transform=transform, crs="EPSG:4326", nodata=-9999,
        band_names=["Red", "Nir"], blocksize=256, validate_cog=has_rio_cogeo, overwrite=False,
    )
    assert cont_cog.stat().st_mtime_ns == mtime_before

    # write_cog_from_grid with different band count than grid.count must work cleanly
    hdr = inspect_raster(cont_cog)
    assert hdr.shape == (H, W) and hdr.band_names == ("Red", "Nir") and hdr.epsg == 4326
    single_from_2band = write_cog_from_grid(
        tmp_path / "single_from_grid.tif",
        checker,
        hdr,
        band_names=["RedOnly"],
        blocksize=256,
    )
    assert inspect_raster(single_from_2band).count == 1

    flt_cog = write_cog(
        tmp_path / "float32.cog.tif",
        np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64),
        transform=transform,
        crs=4326,
        nodata=-9999.0,
        band_names=["prob"],
        blocksize=64,
        validate_cog=has_rio_cogeo,
    )
    flt_read, flt_grid = read_raster_window(flt_cog, bands=1)
    assert flt_read.dtype == np.float32 and flt_grid.epsg == 4326

    # Out-of-bounds window clips cleanly and matches grid.shape and transform
    oob_win = Window(col_off=H - 10, row_off=W - 12, width=32, height=32)
    oob_arr, oob_grid = read_raster_window(cont_cog, bands=[2], window=oob_win)
    assert oob_arr.shape == (1, 12, 10) and oob_grid.shape == (12, 10)

    win = Window(col_off=10, row_off=20, width=32, height=24)
    w_arr, w_grid = read_raster_window(cont_cog, bands=[2], window=win)
    assert w_arr.shape == (1, 24, 32) and w_grid.shape == (24, 32)
    assert np.array_equal(w_arr[0], band_nir[20:44, 10:42])

    mb_dict, _ = read_multiband_cog(cont_cog, band_names=["Nir"], window=win, as_torch=True, device="cpu")
    assert isinstance(mb_dict["Nir"], torch.Tensor) and mb_dict["Nir"].dtype == torch.int16
    assert torch.equal(mb_dict["Nir"], torch.from_numpy(band_nir[20:44, 10:42]))
    with pytest.raises(KeyError):
        read_multiband_cog(cont_cog, band_names=["NoSuchBand"])

    geos = transform.to_gdal()
    t1 = _write_gtiff(tmp_path / "s1.tif", np.full((32, 32), 111, dtype=np.int16), geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    t2 = _write_gtiff(tmp_path / "s2.tif", np.full((32, 32), 222, dtype=np.int16), geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    t_bad = _write_gtiff(tmp_path / "bad.tif", np.full((16, 16), 333, dtype=np.int16), geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    t_crs = _write_gtiff(tmp_path / "crs.tif", np.full((32, 32), 111, dtype=np.int16), geos=geos, epsg=32614, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    t_dt = _write_gtiff(tmp_path / "dt.tif", np.full((32, 32), 111, dtype=np.uint8), geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Byte, nodata=255)

    stack_t, _ = read_raster_stack([t1, t2], max_workers=2, as_torch=True, device="cpu")
    assert stack_t.shape == (2, 32, 32) and int(stack_t[0, 0, 0]) == 111 and int(stack_t[1, 0, 0]) == 222
    with pytest.raises(ValueError):
        read_raster_stack([t1, t_bad], max_workers=2)
    with pytest.raises(ValueError):
        read_raster_stack([t1, t_crs], max_workers=2)
    with pytest.raises(ValueError):
        read_raster_stack([t1, t_dt], max_workers=2)

    packed = pack_geotiffs_to_multiband_cog(
        {"Blue": t1, "Red": t2}, tmp_path / "packed.cog.tif", blocksize=64, validate_cog=has_rio_cogeo,
    )
    p_bands, _ = read_multiband_cog(packed)
    assert set(p_bands.keys()) == {"Blue", "Red"}
    assert np.all(p_bands["Blue"] == 111) and np.all(p_bands["Red"] == 222)

    par_tasks_serial = [
        CogWriteTask(
            path=tmp_path / "par_serial" / f"tile_{i}.cog.tif",
            data=np.full((2, 64, 64), 100 * (i + 1), dtype=np.int16) if i % 2 == 0 else None,
            data_fn=(lambda k=i: torch.full((2, 64, 64), 100 * (k + 1), dtype=torch.int16)) if i % 2 == 1 else None,
            kwargs=dict(transform=transform, crs=4326, nodata=-9999, band_names=["B1", "B2"], blocksize=64, validate_cog=has_rio_cogeo),
        )
        for i in range(6)
    ]
    par_tasks_multi = [
        CogWriteTask(
            path=tmp_path / "par_multi" / f"tile_{i}.cog.tif",
            data=t.data,
            data_fn=t.data_fn,
            kwargs=dict(t.kwargs),
        )
        for i, t in enumerate(par_tasks_serial)
    ]
    assert write_cogs_parallel([], max_workers=4) == []
    out_serial = write_cogs_parallel(par_tasks_serial, max_workers=1)
    out_multi = write_cogs_parallel(par_tasks_multi, max_workers=4)
    assert len(out_serial) == len(out_multi) == 6
    for i, (ps, pm) in enumerate(zip(out_serial, out_multi)):
        assert ps.name == f"tile_{i}.cog.tif" and pm.name == f"tile_{i}.cog.tif"
        bs, _ = read_multiband_cog(ps)
        bm, _ = read_multiband_cog(pm)
        assert np.array_equal(bs["B1"], bm["B1"]) and np.all(bm["B1"] == 100 * (i + 1))


def test_stac_1_0_export_and_doy_intervals(tmp_path):
    import json
    import pystac

    from awards.common.intervals import CompositeFrequency, CompositeRule, get_doy_range
    from awards.io import (
        awards_interval,
        awards_range_interval,
        build_stac_item,
        write_cog,
        write_stac_catalog,
    )
    from awards.io.stac_export import format_iso_utc

    # Naive datetime must be treated as UTC without local timezone shifting
    assert format_iso_utc(datetime(2022, 5, 1, 12, 0, 0)) == "2022-05-01T12:00:00Z"

    for freq_name in ("CF_1_Week", "CF_10_Day", "CF_15_Day", "CF_2_Week", "CF_3_Month", "CF_1_Year"):
        rule = CompositeRule.get_rule(CompositeFrequency[freq_name])
        for period in sorted({1, min(2, rule.cnt), rule.cnt}):
            s_dt, e_dt = awards_interval(2023, freq_name, period)
            doy_rng = get_doy_range(rule, period)
            assert s_dt.timetuple().tm_yday == doy_rng[0]
            if period == rule.cnt:
                assert (e_dt.month, e_dt.day) == (12, 31)
            else:
                assert e_dt.timetuple().tm_yday == doy_rng[-1]

    s366, e366 = awards_interval(2024, "CF_1_Day", 366)
    assert (s366.month, s366.day) == (12, 31) and (e366.hour, e366.minute, e366.second) == (23, 59, 59)
    with pytest.raises(ValueError):
        awards_interval(2023, "CF_1_Day", 366)

    sm, em = awards_interval(2024, "CF_1_Month", 2)
    assert (sm.day, em.day) == (1, 29)
    sr, er = awards_range_interval("2021.52", "2022.05", "CF_1_Week")
    assert sr.year == 2021 and er.year == 2022 and er > sr

    # Build real COGs (geographic int16, float32 with NaN nodata, and crop class uint8)
    tf = Affine.translation(-100.0, 41.0) * Affine.scale(0.00025, -0.00025)
    sr_cog = write_cog(
        tmp_path / "sr.tif",
        np.stack([np.full((32, 32), 1200, dtype=np.int16), np.full((32, 32), 4800, dtype=np.int16)], axis=0),
        transform=tf, crs=4326, nodata=-9999, band_names=["Red", "Nnir"], blocksize=64,
    )
    nan_cog = write_cog(
        tmp_path / "nan.tif",
        np.full((32, 32), 0.5, dtype=np.float32),
        transform=tf, crs=4326, nodata=float("nan"), band_names=["score"], blocksize=64,
    )
    cls_cog = write_cog(
        tmp_path / "crop_map.tif",
        np.full((32, 32), 1, dtype=np.uint8),
        transform=tf, crs=4326, nodata=255, band_names=["class_id"], discrete=True, blocksize=64,
    )

    custom_proj = "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    tf_aea = Affine.translation(-350000.0, 1900000.0) * Affine.scale(30.0, -30.0)
    custom_cog = write_cog(
        tmp_path / "custom_crs.tif",
        np.full((32, 32), 100, dtype=np.int16),
        transform=tf_aea, crs=custom_proj, nodata=-9999, band_names=["Red"], blocksize=64,
    )

    s_dt, e_dt = awards_interval(2022, "CF_1_Week", 4)
    it1 = build_stac_item("item-1", {"sr": sr_cog, "score": nan_cog}, start_datetime=s_dt, end_datetime=e_dt)
    it2 = build_stac_item("item-2", {"crop_map": cls_cog}, start_datetime=s_dt, end_datetime=e_dt)
    it3 = build_stac_item("item-3", {"aea": custom_cog}, start_datetime=s_dt, end_datetime=e_dt)

    # Verify proj:code on EPSG, true WKT2_2019 on non-EPSG CRS, meters spatial_resolution, JSON-safe "nan", and crop_map role
    assert it1.assets["sr"].extra_fields["proj:code"] == "EPSG:4326"
    assert "PROJCRS" in it3.assets["aea"].extra_fields["proj:wkt2"]
    res_m = it1.assets["sr"].extra_fields["raster:bands"][0]["spatial_resolution"]
    assert 15.0 < res_m < 40.0, f"Expected ~24-28 m resolution, got {res_m}"
    assert it1.assets["score"].extra_fields["raster:bands"][0]["nodata"] == "nan"
    assert it2.assets["crop_map"].roles == ["data"]

    # Strict JSON serialization (allow_nan=False) and merge_existing=True across separate writes
    stac_dir = tmp_path / "stac"
    cat1 = write_stac_catalog(stac_dir, [it1], catalog_id="awards-test", collection_id="col", merge_existing=True)
    cat2 = write_stac_catalog(stac_dir, [it2], catalog_id="awards-test", collection_id="col", merge_existing=True)
    assert cat1 == cat2 and cat2.is_file()
    loaded = pystac.Catalog.from_file(str(cat2))
    items = sorted(loaded.get_items(recursive=True), key=lambda it: it.id)
    assert [it.id for it in items] == ["item-1", "item-2"]
    for it in items:
        json.dumps(it.to_dict(), allow_nan=False)
        for asset in it.assets.values():
            assert not Path(asset.href).is_absolute()
            assert Path(asset.get_absolute_href()).is_file()


def test_static_warp_lut_bit_exact_against_gdal_warp(tmp_path):
    from awards.geo import (
        apply_warp_lut,
        build_warp_lut,
        load_warp_lut,
        parse_deg_tile_bounds,
    )

    repo_shp = REPO_ROOT / "config" / "shp" / "N40W100.shp"
    ds_shp = ogr.Open(str(repo_shp))
    xmin, xmax, ymin, ymax = ds_shp.GetLayer(0).GetExtent()
    ds_shp = None
    assert parse_deg_tile_bounds("N40W100") == (xmin, ymin, xmax, ymax)
    assert parse_deg_tile_bounds("S24W056") == (-56.0, -24.0, -55.0, -23.0)
    for bad_deg in ("INVALID", "N95W100", "N40W190"):
        with pytest.raises(ValueError):
            parse_deg_tile_bounds(bad_deg)

    shp_bounds = (-100.012, 40.000, -100.000, 40.012)
    shp_path = _write_poly_shp(
        tmp_path / "N40W100_sub.shp",
        [(-100.012, 40.000), (-100.000, 40.000), (-100.000, 40.012), (-100.012, 40.012), (-100.012, 40.000)],
    )
    geos_utm = (413650.0, 30.0, 0.0, 4429450.0, 0.0, -30.0)
    H_u, W_u = 45, 35
    rng = np.random.default_rng(2026)

    arr_i16 = rng.integers(100, 9500, size=(H_u, W_u), dtype=np.int16)
    arr_i16[5:12, 8:15] = -9999
    arr_u8 = rng.integers(0, 10, size=(H_u, W_u), dtype=np.uint8)
    arr_u8[5:12, 8:15] = 255
    arr_u16 = rng.integers(100, 45000, size=(H_u, W_u), dtype=np.uint16)
    arr_u16[5:12, 8:15] = 0
    arr_f32 = rng.uniform(0.0, 1.0, size=(H_u, W_u)).astype(np.float32)
    arr_f32[5:12, 8:15] = np.nan

    src_i16_tif = _write_gtiff(tmp_path / "utm_i16.tif", arr_i16, geos=geos_utm, epsg=32614, gdal_dtype=gdal.GDT_Int16, nodata=-9999)
    src_u8_tif = _write_gtiff(tmp_path / "utm_u8.tif", arr_u8, geos=geos_utm, epsg=32614, gdal_dtype=gdal.GDT_Byte, nodata=255)
    res = 0.00025

    ref_i16_tif = tmp_path / "gdal_warp_i16.tif"
    ref_u8_tif = tmp_path / "gdal_warp_u8.tif"
    for src_p, dst_p in ((src_i16_tif, ref_i16_tif), (src_u8_tif, ref_u8_tif)):
        wds = gdal.Warp(
            str(dst_p),
            str(src_p),
            dstSRS="EPSG:4326",
            xRes=res,
            yRes=res,
            outputBounds=shp_bounds,
            resampleAlg=gdal.GRA_NearestNeighbour,
            targetAlignedPixels=False,
        )
        wds.FlushCache()
        wds = None

    with rasterio.open(ref_i16_tif) as ds_ref:
        ref_i16 = ds_ref.read(1)
        ref_geos = ds_ref.transform.to_gdal()
        ref_shape = (ds_ref.height, ds_ref.width)
    with rasterio.open(ref_u8_tif) as ds_ref_u8:
        ref_u8 = ds_ref_u8.read(1)

    assert np.any(ref_i16 == -9999) and np.any(ref_i16 != -9999)

    # Read-only shapefile regression: chmod 0o444 on all shapefile sidecars must succeed!
    shp_parts = list(shp_path.parent.glob(f"{shp_path.stem}.*"))
    for p in shp_parts:
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    try:
        cache_dir = tmp_path / "lut_cache"
        warp_lut = build_warp_lut(src_i16_tif, resolution=res, ref_shp=shp_path, cache_dir=cache_dir)
    finally:
        for p in shp_parts:
            os.chmod(p, 0o644)

    assert warp_lut.dst_grid.shape == ref_shape
    assert np.allclose(warp_lut.dst_grid.geotransform, ref_geos, atol=1e-12)
    assert np.any(warp_lut.lut < 0) and np.any(warp_lut.lut >= 0)

    warp_lut_cached = build_warp_lut(src_i16_tif, resolution=res, ref_shp=shp_path, cache_dir=cache_dir)
    assert warp_lut_cached.key == warp_lut.key
    assert np.array_equal(warp_lut_cached.lut, warp_lut.lut)
    cache_files = list(cache_dir.glob("warp_lut_*.npz"))
    assert len(cache_files) == 1
    assert np.array_equal(load_warp_lut(cache_files[0]).lut, warp_lut.lut)

    out_i16_np = apply_warp_lut(warp_lut, arr_i16, src_nodata=-9999, dst_nodata=-9999)
    out_u8_np = apply_warp_lut(warp_lut, arr_u8, src_nodata=255, dst_nodata=255)
    out_u16_np = apply_warp_lut(warp_lut, arr_u16, src_nodata=0, dst_nodata=0)
    out_f32_np = apply_warp_lut(warp_lut, arr_f32, src_nodata=np.nan, dst_nodata=-1.0)
    assert np.array_equal(out_i16_np, ref_i16)
    assert np.array_equal(out_u8_np, ref_u8)
    assert not np.any(np.isnan(out_f32_np)) and np.any(out_f32_np == -1.0)

    # Shape validation and fill-value range validation
    with pytest.raises(ValueError, match="src_grid.shape"):
        apply_warp_lut(warp_lut, arr_i16[:10, :10], src_nodata=-9999, dst_nodata=-9999)
    with pytest.raises(ValueError, match="out of range"):
        apply_warp_lut(warp_lut, arr_u8, src_nodata=255, dst_nodata=-1)

    for dev in _available_devices():
        lut_dev = warp_lut.to(dev)
        out_2d = apply_warp_lut(lut_dev, torch.from_numpy(arr_i16).to(dev), src_nodata=-9999, dst_nodata=-9999)
        assert np.array_equal(out_2d.cpu().numpy(), ref_i16), f"PyTorch 2D ({dev}) != gdal.Warp!"

        # Native torch.uint16 (Sentinel-2 raw dtype) and NaN float32 src_nodata
        out_u16_pt = apply_warp_lut(lut_dev, torch.from_numpy(arr_u16).to(dev), src_nodata=0, dst_nodata=0)
        assert np.array_equal(out_u16_pt.cpu().numpy(), out_u16_np)
        out_f32_pt = apply_warp_lut(lut_dev, torch.from_numpy(arr_f32).to(dev), src_nodata=np.nan, dst_nodata=-1.0)
        assert np.array_equal(out_f32_pt.cpu().numpy(), out_f32_np)

        stack_4d = np.stack([np.stack([arr_i16, arr_i16, arr_i16]), np.stack([arr_i16, arr_i16, arr_i16])])
        out_4d = apply_warp_lut(lut_dev, torch.from_numpy(stack_4d).to(dev), src_nodata=-9999, dst_nodata=-9999)
        assert out_4d.shape == (2, 3, *ref_shape)
        for ti in range(2):
            for bi in range(3):
                assert np.array_equal(out_4d[ti, bi].cpu().numpy(), ref_i16)

    remap_ds = gdal.Warp(
        "", str(src_i16_tif),
        options=gdal.WarpOptions(
            format="MEM", dstSRS="+proj=latlong", resampleAlg="near",
            outputBounds=shp_bounds,
            xRes=res, yRes=res, srcNodata=-9999, dstNodata=-32768,
        ),
    )
    ref_remap = remap_ds.GetRasterBand(1).ReadAsArray()
    remap_ds = None
    assert np.array_equal(apply_warp_lut(warp_lut, arr_i16, src_nodata=-9999, dst_nodata=-32768), ref_remap)
    assert np.array_equal(apply_warp_lut(warp_lut, torch.from_numpy(arr_i16), src_nodata=-9999, dst_nodata=-32768).numpy(), ref_remap)

    tri_shp = _write_poly_shp(
        tmp_path / "triangle.shp",
        [(-100.010, 40.002), (-100.002, 40.002), (-100.006, 40.010), (-100.010, 40.002)],
    )
    lut_tri = build_warp_lut(
        src_i16_tif, resolution=res, bounds=(-100.012, 40.000, -100.000, 40.012), cutline_shp=tri_shp,
    )
    ref_tri_ds = gdal.Warp(
        "", str(src_i16_tif),
        options=gdal.WarpOptions(
            format="MEM", dstSRS="+proj=latlong", resampleAlg="near",
            outputBounds=(-100.012, 40.000, -100.000, 40.012),
            xRes=res, yRes=res, srcNodata=-9999, dstNodata=-9999, cutlineDSName=str(tri_shp),
        ),
    )
    ref_tri = ref_tri_ds.GetRasterBand(1).ReadAsArray()
    ref_tri_ds = None
    assert np.array_equal(apply_warp_lut(lut_tri, arr_i16, src_nodata=-9999, dst_nodata=-9999), ref_tri)

    lut_deg = build_warp_lut(src_i16_tif, resolution=0.05, deg_tile="N40W100")
    lut_shp = build_warp_lut(src_i16_tif, resolution=0.05, ref_shp=repo_shp)
    assert np.array_equal(lut_deg.lut, lut_shp.lut)
    assert lut_deg.dst_grid.bounds == pytest.approx((-100.0, 40.0, -99.0, 41.0))


def test_device_io_warp_and_stac_discovery_regressions(tmp_path):
    from rasterio.windows import Window

    from awards.compute.device import as_device_tensor
    from awards.geo.warp_lut import apply_warp_lut, build_warp_lut, load_warp_lut, parse_deg_tile_bounds
    from awards.io.cog_writer import pack_geotiffs_to_multiband_cog, write_cog_from_grid
    from awards.io.reader import inspect_raster, read_multiband_cog, read_raster_stack, read_raster_window
    from awards.io.stac_discovery import discover_local_hls, discover_local_s2

    devices = _available_devices()

    # Layer 0: device.py float64 MPS & int32 precision preservation
    big_f64 = np.array([16777217.0], dtype=np.float64)
    u16_np = np.array([42, 65535], dtype=np.uint16)
    for dev in devices:
        ti = as_device_tensor(big_f64, device=dev, dtype=torch.int32)
        assert int(ti.cpu().item()) == 16777217
        tu = as_device_tensor(u16_np, device=dev)
        assert tu.dtype == torch.uint16
        t_f64 = as_device_tensor(torch.tensor([1.5], dtype=torch.float64), device=dev)
        t_back = as_device_tensor(t_f64, device="cpu", dtype=torch.float64)
        assert t_back.dtype == torch.float64 and float(t_back.item()) == 1.5
        if dev == "mps":
            t_mps = torch.tensor([1.25], dtype=torch.float32, device="mps")
            assert as_device_tensor(t_mps, dtype=torch.float64).dtype == torch.float32

    # Layer 1: fractional window clipping, check_nodata, P0 #2 write_cog_from_grid on device/grad tensors
    tf = Affine.translation(-100.0, 41.0) * Affine.scale(0.001, -0.001)
    geos = tf.to_gdal()
    f64_tif = _write_gtiff(
        tmp_path / "f64.tif", np.arange(256, dtype=np.float64).reshape(16, 16),
        geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Float64, nodata=-9999.0,
    )
    f64_other_nd = _write_gtiff(
        tmp_path / "f64_other.tif", np.ones((16, 16), dtype=np.float64),
        geos=geos, epsg=4326, gdal_dtype=gdal.GDT_Float64, nodata=-32768.0,
    )
    arr_w, grid_w = read_raster_window(f64_tif, bands=1, window=Window(10.6, 10.6, 5.5, 5.5))
    assert arr_w.shape == grid_w.shape == (6, 6)

    # Default check_nodata=False allows mixed nodata (needed for JP2+COG), check_nodata=True rejects it
    read_raster_stack([f64_tif, f64_other_nd], max_workers=1)
    with pytest.raises(ValueError, match="nodata"):
        read_raster_stack([f64_tif, f64_other_nd], max_workers=1, check_nodata=True)
    with pytest.raises(ValueError, match="nodata"):
        pack_geotiffs_to_multiband_cog({"A": f64_tif, "B": f64_other_nd}, tmp_path / "mixed.tif", blocksize=64)

    ref_grid = inspect_raster(f64_tif)
    for dev in devices:
        st_t, _ = read_raster_stack([f64_tif], as_torch=True, device=dev)
        assert st_t.device.type == dev.split(":")[0]
        mb_t, _ = read_multiband_cog(f64_tif, as_torch=True, device=dev)
        assert next(iter(mb_t.values())).device.type == dev.split(":")[0]
        grad_t = torch.ones((16, 16), dtype=torch.float32, device=dev, requires_grad=True)
        out_p = write_cog_from_grid(tmp_path / f"grad_{dev.replace(':', '_')}.tif", grad_t, ref_grid, blocksize=64)
        assert out_p.is_file() and out_p.stat().st_size > 0

    # warp_lut: S00/W000 rejection, np.float32(nan) remap, non-integer float fill rejection, corrupt cache recovery
    for bad_deg in ("S00E000", "S00W010", "N40W000"):
        with pytest.raises(ValueError):
            parse_deg_tile_bounds(bad_deg)

    src_i16 = _write_gtiff(
        tmp_path / "utm_src.tif", np.full((16, 16), 500, dtype=np.int16),
        geos=(500000.0, 30.0, 0.0, 4500000.0, 0.0, -30.0), epsg=32614, gdal_dtype=gdal.GDT_Int16, nodata=-9999,
    )
    lut_cache = tmp_path / "corrupt_cache"
    lut = build_warp_lut(src_i16, resolution=0.001, bounds=(-99.005, 40.645, -98.995, 40.655), cache_dir=lut_cache)
    cache_npz = next(lut_cache.glob("warp_lut_*.npz"))
    loaded_lut = load_warp_lut(cache_npz)
    assert loaded_lut.src_grid.dtype == np.dtype(np.int16) and loaded_lut.src_grid.nodata == -9999.0
    cache_npz.write_bytes(b"corrupted-not-a-zip")
    rebuilt_lut = build_warp_lut(src_i16, resolution=0.001, bounds=(-99.005, 40.645, -98.995, 40.655), cache_dir=lut_cache)
    assert np.array_equal(rebuilt_lut.lut, lut.lut)

    f32_arr = np.full((16, 16), 1.0, dtype=np.float32)
    f32_arr[:4, :4] = np.float32(np.nan)
    out_np = apply_warp_lut(lut, f32_arr, src_nodata=np.float32(np.nan), dst_nodata=-1.0)
    assert not np.any(np.isnan(out_np))
    for dev in devices:
        out_pt = apply_warp_lut(lut.to(dev), torch.from_numpy(f32_arr).to(dev), src_nodata=np.float32(np.nan), dst_nodata=-1.0)
        assert np.array_equal(out_pt.cpu().numpy(), out_np)
    with pytest.raises(ValueError, match="integer"):
        apply_warp_lut(lut, np.ones((16, 16), dtype=np.int16), src_nodata=-9999, dst_nodata=1.5)

    # stac_discovery: invalid dates (2023366) skipped, lowercase .safe matched
    bad_hls = tmp_path / "hls_bad" / "HLS.L30.T14TNL.2023366T170000.v2.0"
    bad_hls.mkdir(parents=True)
    (bad_hls / "HLS.L30.T14TNL.2023366T170000.v2.0.Fmask.tif").write_bytes(b"x")
    assert discover_local_hls(tmp_path / "hls_bad") == []

    lc_safe = tmp_path / "s2_lc" / "s2a_msil2a_20240703t170000_n0510_r083_t14tnl_20240703t200000.safe"
    img_dir = lc_safe / "GRANULE" / "L2A_T14TNL_A000001_20240703T170000" / "IMG_DATA" / "R10m"
    img_dir.mkdir(parents=True)
    (img_dir / "T14TNL_20240703T170000_B04_10m.jp2").write_bytes(b"x")
    found_s2 = discover_local_s2(tmp_path / "s2_lc")
    assert len(found_s2) == 1 and found_s2[0].tile == "14TNL" and found_s2[0].sensor == "S2A"


def test_stac_sibling_collections_and_antimeridian_regressions(tmp_path):
    pystac = pytest.importorskip("pystac")
    from datetime import timezone

    from awards.io.cog_writer import write_cog
    from awards.io.stac_export import build_stac_item, write_stac_catalog

    tf1 = Affine.translation(-100.0, 41.0) * Affine.scale(0.01, -0.01)
    cog1 = write_cog(tmp_path / "a.tif", np.ones((8, 8), dtype=np.int16), transform=tf1, crs=4326, nodata=-9999, blocksize=64)
    cog2 = write_cog(tmp_path / "b.tif", np.ones((8, 8), dtype=np.int16), transform=tf1, crs=4326, nodata=-9999, blocksize=64)

    t0 = datetime(2024, 7, 1, tzinfo=timezone.utc)
    t1 = datetime(2024, 7, 2, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="end_datetime"):
        build_stac_item("bad-dt", {"sr": cog1}, start_datetime=t1, end_datetime=t0)

    it_a = build_stac_item("it-a", {"sr": cog1}, start_datetime=t0, end_datetime=t1)
    it_b = build_stac_item("it-b", {"sr": cog2}, start_datetime=t0, end_datetime=t1)
    stac_dir = tmp_path / "stac_multi"
    write_stac_catalog(stac_dir, [it_a], catalog_id="root", collection_id="col-a", merge_existing=True)
    cat_p = write_stac_catalog(stac_dir, [it_b], catalog_id="root", collection_id="col-b", merge_existing=True)

    cat = pystac.Catalog.from_file(str(cat_p))
    child_ids = sorted(c.id for c in cat.get_children())
    assert child_ids == ["col-a", "col-b"]
    for it in cat.get_items(recursive=True):
        for asset in it.assets.values():
            assert not Path(asset.href).is_absolute()
            assert Path(asset.get_absolute_href()).is_file()

    # Antimeridian bbox union must not collapse and exclude items
    it_am = build_stac_item("it-am", {"sr": cog1}, start_datetime=t0, end_datetime=t1)
    it_am.bbox = [179.0, -10.0, -179.0, -9.0]
    it_std = build_stac_item("it-std", {"sr": cog2}, start_datetime=t0, end_datetime=t1)
    it_std.bbox = [10.0, 20.0, 11.0, 21.0]
    cat_am_p = write_stac_catalog(tmp_path / "stac_am", [it_am, it_std], catalog_id="am", collection_id="col-am", merge_existing=False)
    col_am = next(pystac.Catalog.from_file(str(cat_am_p)).get_children())
    assert col_am.extent.spatial.bboxes[0] == [-180.0, -10.0, 180.0, 21.0]
