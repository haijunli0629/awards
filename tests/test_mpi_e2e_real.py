"""
Real multi-rank MPI integration test (run via `mpirun -n 2 python tests/test_mpi_e2e_real.py`).

Tests actual MPI collective paths (scatter/send/recv/gather/bcast) with rank_size >= 2
and real GDAL GeoTIFF I/O on disk across:
  1. _mpi_band_basic_comp (S2 median compositing + MetaIdx + Jan MetaDoy)
  2. _mpi_band (CntComposite AllObs / ValidObs preserving 255 NoData)
  3. mpi_brdf_correct (parallel BRDF/NBAR across ranks)
  4. mpi_predict + mpi_aggregate (2-rank ML inference + multi-crop aggregation)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from mpi4py import MPI
from osgeo import gdal, osr

gdal.UseExceptions()

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def _write_tif(path: Path, arr: np.ndarray, gdal_dtype: int, nodata, geos, epsg: int = 32614) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = arr.shape
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), cols, rows, 1, gdal_dtype, options=["COMPRESS=LZW", "TILED=YES"])
    ds.SetGeoTransform(geos)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    band.WriteArray(arr)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None
    return str(path)


def _read_tif(path: str | Path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    assert ds is not None, f"Could not open {path}"
    b = ds.GetRasterBand(1)
    arr = b.ReadAsArray()
    nd = b.GetNoDataValue()
    dt = b.DataType
    ds = None
    return arr, nd, dt


def main():
    assert size >= 2, f"Must run with at least 2 MPI ranks (got {size})"

    from awards.common import const
    from awards.common.img import ImgSpace
    from awards.composite.core.mpi import _mpi_band, _mpi_band_basic_comp
    from awards.composite.core.strategy import CntComposite, CompositeFrequency, MedianComposite
    from awards.ml.agg import mpi_aggregate
    from awards.ml.rf import mpi_predict
    from awards.ml.rf.core.rf_img import RfMetMultiDirImgSpace
    from awards.s2.brdf import mpi_brdf_correct
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    tmp_str = tempfile.mkdtemp(prefix="awards_mpi_e2e_") if rank == 0 else None
    tmp_dir = Path(comm.bcast(tmp_str, root=0))

    try:
        geos = (500000.0, 10.0, 0.0, 4500000.0, 0.0, -10.0)
        H, W = 12, 12

        # ------------------------------------------------------------------
        # 1. MPI Median Composite (_mpi_band_basic_comp._core_do)
        # ------------------------------------------------------------------
        if rank == 0:
            # 3 January dates (DOY 1, 2, 3) -> verify NO cascading MetaDoy overwrite!
            a0 = np.full((H, W), 1000, dtype=np.int16)
            a1 = np.full((H, W), 2000, dtype=np.int16)
            a2 = np.full((H, W), 3000, dtype=np.int16)
            # Pixel (0,0) only valid on date 0 (DOY 1); pixel (11,11) all NoData
            a1[0, 0] = const.Int16_NoData
            a2[0, 0] = const.Int16_NoData
            a0[11, 11] = a1[11, 11] = a2[11, 11] = const.Int16_NoData

            f0 = _write_tif(tmp_dir / "T14TNL_20220101T170000_NBAR_B08_10m.tif", a0, gdal.GDT_Int16, const.Int16_NoData, geos)
            f1 = _write_tif(tmp_dir / "T14TNL_20220102T170000_NBAR_B08_10m.tif", a1, gdal.GDT_Int16, const.Int16_NoData, geos)
            f2 = _write_tif(tmp_dir / "T14TNL_20220103T170000_NBAR_B08_10m.tif", a2, gdal.GDT_Int16, const.Int16_NoData, geos)
            files = [f0, f1, f2]
        else:
            files = None
        files = comm.bcast(files, root=0)

        img_space = ImgSpace(const.Satellite.S2, files)
        comp = MedianComposite(CompositeFrequency.CF_10_Day, invalid_data=[const.Int16_NoData])
        out_val = str(tmp_dir / "mpi_comp.tif")
        out_idx = str(tmp_dir / "mpi_idx.tif")
        out_doy = str(tmp_dir / "mpi_doy.tif")
        _mpi_band_basic_comp._core_do(
            img_space,
            meta_idx_out_tif=out_idx, meta_doy_out_tif=out_doy, comp_out_tif=out_val,
            batch_size_in_height=6, batch_size_in_width=6,
            composite=comp, idx_doy_dict={0: 1, 1: 2, 2: 3}, with_overwrite=True,
        )
        comm.Barrier()
        if rank == 0:
            v, nd_v, _ = _read_tif(out_val)
            ix, nd_ix, dt_ix = _read_tif(out_idx)
            dy, nd_dy, _ = _read_tif(out_doy)
            assert v[5, 5] == 2000 and ix[5, 5] == 1 and dy[5, 5] == 2
            assert v[0, 0] == 1000 and ix[0, 0] == 0 and dy[0, 0] == 1
            assert v[11, 11] == const.Int16_NoData and ix[11, 11] == const.Int16_NoData and dy[11, 11] == const.Int16_NoData
            assert dt_ix == gdal.GDT_Int16 and nd_ix == const.Int16_NoData
            print("[PASS] 1. MPI median composite (_mpi_band_basic_comp)")

        # ------------------------------------------------------------------
        # 2. MPI Observation Count (_mpi_band._core_do with CntComposite)
        # ------------------------------------------------------------------
        if rank == 0:
            # ValidObs counts == 0; all-cloudy [1, 1] -> 0; out-of-swath [255, 255] MUST stay 255!
            m0 = np.zeros((H, W), dtype=np.uint8)
            m1 = np.ones((H, W), dtype=np.uint8)
            m0[5, 5] = 1
            m1[5, 5] = 1
            m0[11, 11] = 255
            m1[11, 11] = 255
            mf0 = _write_tif(tmp_dir / "T14TNL_20220101T170000_Cld_10m.tif", m0, gdal.GDT_Byte, 255, geos)
            mf1 = _write_tif(tmp_dir / "T14TNL_20220102T170000_Cld_10m.tif", m1, gdal.GDT_Byte, 255, geos)
            mfiles = [mf0, mf1]
        else:
            mfiles = None
        mfiles = comm.bcast(mfiles, root=0)

        m_space = ImgSpace(const.Satellite.S2, mfiles)
        cnt_comp = CntComposite(CompositeFrequency.CF_10_Day, invalid_data=[255, 1])  # count only clear (0)
        out_cnt = str(tmp_dir / "mpi_valid_obs.tif")
        _mpi_band._core_do(
            m_space, out_tif=out_cnt,
            batch_size_in_height=6, batch_size_in_width=6,
            composite=cnt_comp, with_meta=False, out_nodata=255,
        )
        comm.Barrier()
        if rank == 0:
            vc, nd_vc, _ = _read_tif(out_cnt)
            assert nd_vc == 255
            assert vc[0, 0] == 1
            assert vc[5, 5] == 0    # observed-but-100%-cloudy -> 0 valid obs (NOT 255 NoData!)
            assert vc[11, 11] == 255  # out-of-swath preserved!
            print("[PASS] 2. MPI ValidObs count (_mpi_band)")

        # ------------------------------------------------------------------
        # 3. MPI BRDF Correction (mpi_brdf_correct.do)
        # ------------------------------------------------------------------
        if rank == 0:
            sr = np.full((H, W), 2500, dtype=np.uint16)
            sr[0, 0] = 0
            b_tif = _write_tif(tmp_dir / "sr_b08.tif", sr, gdal.GDT_UInt16, 0, geos)
            sza_tif = _write_tif(tmp_dir / "sza.tif", np.full((H, W), 3000, dtype=np.uint16), gdal.GDT_UInt16, 0, geos)
            saa_tif = _write_tif(tmp_dir / "saa.tif", np.full((H, W), 34000, dtype=np.uint16), gdal.GDT_UInt16, 0, geos)
            vza_tif = _write_tif(tmp_dir / "vza.tif", np.full((H, W), 800, dtype=np.uint16), gdal.GDT_UInt16, 0, geos)
            vaa_tif = _write_tif(tmp_dir / "vaa.tif", np.full((H, W), 10000, dtype=np.uint16), gdal.GDT_UInt16, 0, geos)
            brdf_files = (b_tif, sza_tif, saa_tif, vza_tif, vaa_tif)
        else:
            brdf_files = None
        b_tif, sza_tif, saa_tif, vza_tif, vaa_tif = comm.bcast(brdf_files, root=0)

        out_nbar = str(tmp_dir / "mpi_nbar.tif")
        mpi_brdf_correct.do(
            const.Satellite.S2, b_tif, "B08", sza_tif, saa_tif, vza_tif, vaa_tif, out_nbar,
            batch_size_in_height=6, batch_size_in_width=6, with_overwrite=True,
        )
        comm.Barrier()
        if rank == 0:
            nb_arr, nb_nd, nb_dt = _read_tif(out_nbar)
            assert nb_dt == gdal.GDT_Int16 and nb_nd == const.Int16_NoData
            assert nb_arr[0, 0] == const.Int16_NoData
            assert 1500 < nb_arr[6, 6] < 3500
            print("[PASS] 3. MPI BRDF/NBAR correction (mpi_brdf_correct)")

        # ------------------------------------------------------------------
        # 4. MPI ML Predict + MPI Aggregate across 2 ranks
        # ------------------------------------------------------------------
        if rank == 0:
            met_dir = tmp_dir / "ml_met"
            f1 = np.full((H, W), 8000, dtype=np.int16)
            f2 = np.full((H, W), 1000, dtype=np.int16)
            f1[6:, :] = 1000
            f2[6:, :] = 8000
            f1[11, :] = const.Int16_NoData
            f2[11, :] = const.Int16_NoData
            _write_tif(met_dir / "S2.N40W100.CF_10_Day.10m.2022.13-30.NBAR_B08.p50.tif",
                       f1, gdal.GDT_Int16, const.Int16_NoData, geos)
            _write_tif(met_dir / "S2.N40W100.CF_10_Day.10m.2022.13-30.NBAR_B11.p50.tif",
                       f2, gdal.GDT_Int16, const.Int16_NoData, geos)
            conf_ini = tmp_dir / "ml.ini"
            conf_ini.write_text("[met]\nfeatures =\n    NBAR_B08.p50\n    NBAR_B11.p50\n\n[train]\nfeatures =\n    NBAR_B08.p50\n    NBAR_B11.p50\n")

            X_tr = np.array([[8000, 1000]] * 20 + [[1000, 8000]] * 20)
            y_c = np.array([1] * 20 + [0] * 20)
            y_s = np.array([0] * 20 + [1] * 20)
            m_c = RandomForestClassifier(n_estimators=10, random_state=1).fit(X_tr, y_c)
            m_s = RandomForestClassifier(n_estimators=10, random_state=1).fit(X_tr, y_s)
            mc_path = str(tmp_dir / "c.model")
            ms_path = str(tmp_dir / "s.model")
            joblib.dump(m_c, mc_path)
            joblib.dump(m_s, ms_path)
            ml_info = (str(met_dir), str(conf_ini), mc_path, ms_path)
        else:
            ml_info = None
        met_dir_s, conf_ini_s, mc_path, ms_path = comm.bcast(ml_info, root=0)

        from awards.util import rf_util
        rf_space = RfMetMultiDirImgSpace("N40W100", {rf_util.STR_MET: met_dir_s}, conf_ini_s, with_dem=False)
        for name, mp in (("corn", mc_path), ("soy", ms_path)):
            mpi_predict.do(
                rf_space, mp, str(tmp_dir / f"{name}.pred.tif"), conf_ini_s,
                is_chunk_mode=True, memory_limit_mb=1,
                batch_size_in_height=6, batch_size_in_width=6,
                with_prob=True, prob_out_tif=str(tmp_dir / f"{name}.prob.tif"),
                with_prob_se=True, prob_se_out_tif=str(tmp_dir / f"{name}.prob_se.tif"),
                with_overwrite=True, n_jobs=1,
            )
        comm.Barrier()

        agg_yml = str(tmp_dir / "agg.yml")
        if rank == 0:
            Path(agg_yml).write_text(f"""tile: N40W100
binary_class:
  - idx: 1
    name: corn
    prob_file: {tmp_dir / 'corn.prob.tif'}
    prob_se_file: {tmp_dir / 'corn.prob_se.tif'}
  - idx: 2
    name: soy
    prob_file: {tmp_dir / 'soy.prob.tif'}
    prob_se_file: {tmp_dir / 'soy.prob_se.tif'}
aggregate_class:
  mask_file: {tmp_dir / 'agg.mask.tif'}
  prob_file: {tmp_dir / 'agg.prob.tif'}
  prob_se_file: {tmp_dir / 'agg.prob_se.tif'}
""")
        comm.Barrier()

        mpi_aggregate.do(agg_yml, is_chunk_mode=True, memory_limit_mb=1,
                         batch_size_in_height=6, batch_size_in_width=6, with_overwrite=True)
        comm.Barrier()

        if rank == 0:
            am, nd_am, _ = _read_tif(tmp_dir / "agg.mask.tif")
            ap, nd_ap, _ = _read_tif(tmp_dir / "agg.prob.tif")
            assert nd_am == 255 and nd_ap == 255
            assert np.all(am[:6, :] == 1)
            assert np.all(am[6:11, :] == 2)
            assert np.all(am[11, :] == 255)
            assert np.all(ap[11, :] == 255)
            print("[PASS] 4. MPI ML predict + aggregate (mpi_predict + mpi_aggregate)")

        # ------------------------------------------------------------------
        # 5. MPI S2 Linear Gap Fill (postprocess/s2/mpi_linear_gap_fill)
        # ------------------------------------------------------------------
        from awards.composite.core.strategy import Composite
        from awards.postprocess.s2 import mpi_linear_gap_fill as s2_mpi_gf

        gf_in = tmp_dir / "s2_gf_in"
        gf_out = tmp_dir / "s2_gf_out"
        if rank == 0:
            geos_deg = (-100.0, 0.001, 0.0, 41.0, 0.0, -0.001)
            # Intervals 1, 2 (gap at pixel (0,0)), [3 missing!], 4 -> tests boundary copy + missing intermediate interval!
            # Interval 1: val=1000, doy=5; Interval 2: val=0 (gap, cur_doy=15); Interval 4: val=4000, doy=35
            # Expected interpolated at interval 2: 1000 + (15-5)/(35-5) * (4000-1000) = 2000
            for nth, val_px, doy_px, idx_px in [
                (1, 1000, 5, 0),
                (2, 0, const.Int16_NoData, const.Int16_NoData),
                (4, 4000, 35, 0),
            ]:
                v_arr = np.full((H, W), 3000, dtype=np.uint16)
                d_arr = np.full((H, W), doy_px if doy_px > 0 else 15, dtype=np.int16)
                ix_arr = np.zeros((H, W), dtype=np.int16)
                v_arr[0, 0] = val_px
                d_arr[0, 0] = doy_px
                ix_arr[0, 0] = idx_px
                stem = f"S2.N40W100.CF_10_Day.10m.2022.{nth:02d}"
                _write_tif(gf_in / f"{stem}.NBAR_B08.tif", v_arr, gdal.GDT_UInt16, 0, geos_deg, epsg=4326)
                _write_tif(gf_in / f"{stem}.MetaDoy-NBAR_B08.tif", d_arr, gdal.GDT_Int16, const.Int16_NoData, geos_deg, epsg=4326)
                _write_tif(gf_in / f"{stem}.MetaIdx-NBAR_B08.tif", ix_arr, gdal.GDT_Int16, const.Int16_NoData, geos_deg, epsg=4326)
                (gf_in / f"{stem}.MetaGranuleList-NBAR_B08.txt").write_text("idx,utm\n0,14TNL\n")
        comm.Barrier()

        s2_comp = Composite(CompositeFrequency.CF_10_Day, invalid_data=[0])
        s2_mpi_gf.process_single_band(
            const.Satellite.S2, str(gf_in), "10m", "NBAR_B08", 2022, s2_comp, str(gf_out),
            nth_of_frequencies=None, batch_size_in_height=6, batch_size_in_width=6,
            with_overwrite=True, with_individual_meta=True,
        )
        comm.Barrier()
        if rank == 0:
            v1, _, _ = _read_tif(gf_out / "S2.N40W100.CF_10_Day.10m.2022.01.NBAR_B08.tif")
            v2, _, _ = _read_tif(gf_out / "S2.N40W100.CF_10_Day.10m.2022.02.NBAR_B08.tif")
            d2, _, _ = _read_tif(gf_out / "S2.N40W100.CF_10_Day.10m.2022.02.MetaDoy-NBAR_B08.tif")
            v4, _, _ = _read_tif(gf_out / "S2.N40W100.CF_10_Day.10m.2022.04.NBAR_B08.tif")
            assert v1[0, 0] == 1000 and v4[0, 0] == 4000  # boundary intervals copied cleanly!
            assert abs(int(v2[0, 0]) - 2000) <= 1  # exact-DOY linear interpolation skipping missing interval 3!
            assert d2[0, 0] == -1
            print("[PASS] 5. MPI S2 linear gap fill (postprocess/s2/mpi_linear_gap_fill)")

        # ------------------------------------------------------------------
        # 6. MPI S2 Degree Tiling (_mpi_a_deg_tiling_comp_med_impl_direct)
        # ------------------------------------------------------------------
        from osgeo import ogr
        from awards.postprocess.core.mpi import _mpi_a_deg_tiling_comp_med_impl_direct as mpi_deg

        deg_in = tmp_dir / "s2_deg_in"
        deg_out = tmp_dir / "s2_deg_out"
        shp_path = tmp_dir / "N40W100.shp"
        if rank == 0:
            drv = ogr.GetDriverByName("ESRI Shapefile")
            ds = drv.CreateDataSource(str(shp_path))
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(4326)
            lyr = ds.CreateLayer("tile", srs, ogr.wkbPolygon)
            ring = ogr.Geometry(ogr.wkbLinearRing)
            for x, y in [(-100.005, 40.000), (-100.000, 40.000), (-100.000, 40.005), (-100.005, 40.005), (-100.005, 40.000)]:
                ring.AddPoint(x, y)
            poly = ogr.Geometry(ogr.wkbPolygon)
            poly.AddGeometry(ring)
            feat = ogr.Feature(lyr.GetLayerDefn())
            feat.SetGeometry(poly)
            lyr.CreateFeature(feat)
            feat = ds = None

            geos_u = (413500.0, 50.0, 0.0, 4429500.0, 0.0, -50.0)
            for utm_t, bval, dval in [("14TML", 2000, 11), ("14TNL", 4000, 13)]:
                tdir = deg_in / utm_t / "10d.10m"
                _write_tif(tdir / f"{utm_t}.CF_10_Day.10m.2022.02.NBAR_B08.tif",
                           np.full((40, 40), bval, dtype=np.int16), gdal.GDT_Int16, const.Int16_NoData, geos_u, epsg=32614)
                _write_tif(tdir / f"{utm_t}.CF_10_Day.10m.2022.02.MetaDoy-NBAR_B08.tif",
                           np.full((40, 40), dval, dtype=np.int16), gdal.GDT_Int16, const.Int16_NoData, geos_u, epsg=32614)
        comm.Barrier()

        mpi_deg.do(
            const.Satellite.S2, str(deg_in), str(deg_out), "N40W100", str(shp_path),
            ["14TML", "14TNL"], ["NBAR_B08"], resolution=0.001, comp_rule="10d.10m",
            with_overwrite=True, batch_size_in_height=3, batch_size_in_width=3,
        )
        comm.Barrier()
        if rank == 0:
            dv, d_nd, _ = _read_tif(deg_out / "N40W100" / "10d.10m" / "S2.N40W100.CF_10_Day.10m.2022.02.NBAR_B08.tif")
            dd, _, _ = _read_tif(deg_out / "N40W100" / "10d.10m" / "S2.N40W100.CF_10_Day.10m.2022.02.MetaDoy-NBAR_B08.tif")
            assert dv.shape == (5, 5)
            assert np.all(dv == 2000) and np.all(dd == 11)
            print("[PASS] 6. MPI S2 degree tiling (_mpi_a_deg_tiling_comp_med_impl_direct)")
            print(f"ALL 6 MULTI-RANK MPI E2E TESTS PASSED ({size} ranks)")
    finally:
        comm.Barrier()
        if rank == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
