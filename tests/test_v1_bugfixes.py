"""Regression test suite verifying all Milestone 0 v1 bug fixes on ritwik-rewrite."""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


def _install_optional_stubs() -> None:
    """Allow importing awards modules in test environments without GDAL/mpi4py/rios."""
    if "osgeo" not in sys.modules:
        osgeo = types.ModuleType("osgeo")
        gdal = types.ModuleType("osgeo.gdal")
        gdal.GDT_Int16 = 3
        gdal.GDT_UInt16 = 2
        gdal.GDT_Byte = 1
        gdal.GDT_Float32 = 6
        gdal.UseExceptions = lambda: None
        gdalconst = types.ModuleType("osgeo.gdalconst")
        gdalconst.GDT_Int16 = 3
        gdalconst.GDT_UInt16 = 2
        gdalconst.GDT_Byte = 1
        gdal_array = types.ModuleType("osgeo.gdal_array")
        osr = types.ModuleType("osgeo.osr")
        ogr = types.ModuleType("osgeo.ogr")
        osgeo.gdal = gdal
        osgeo.gdalconst = gdalconst
        osgeo.gdal_array = gdal_array
        osgeo.osr = osr
        osgeo.ogr = ogr
        sys.modules["osgeo"] = osgeo
        sys.modules["osgeo.gdal"] = gdal
        sys.modules["osgeo.gdalconst"] = gdalconst
        sys.modules["osgeo.gdal_array"] = gdal_array
        sys.modules["osgeo.osr"] = osr
        sys.modules["osgeo.ogr"] = ogr

    if "mpi4py" not in sys.modules:
        mpi4py = types.ModuleType("mpi4py")
        mpi = types.ModuleType("mpi4py.MPI")
        pkl5 = types.ModuleType("mpi4py.util.pkl5")
        util = types.ModuleType("mpi4py.util")

        class _DummyComm:
            def Get_rank(self):
                return 0

            def Get_size(self):
                return 1

            def bcast(self, obj, root=0):
                return obj

        mpi.COMM_WORLD = _DummyComm()
        mpi.Get_processor_name = lambda: "test-host"
        pkl5.Intracomm = lambda comm: comm
        util.pkl5 = pkl5
        mpi4py.MPI = mpi
        mpi4py.util = util
        sys.modules["mpi4py"] = mpi4py
        sys.modules["mpi4py.MPI"] = mpi
        sys.modules["mpi4py.util"] = util
        sys.modules["mpi4py.util.pkl5"] = pkl5

    if "rios" not in sys.modules:
        rios = types.ModuleType("rios")
        applier = types.ModuleType("rios.applier")
        rios.applier = applier
        sys.modules["rios"] = rios
        sys.modules["rios.applier"] = applier

    if "earthaccess" not in sys.modules:
        ea = types.ModuleType("earthaccess")
        ea.search_data = lambda **kwargs: []
        ea.login = lambda **kwargs: None
        ea.get_requests_https_session = lambda: None
        sys.modules["earthaccess"] = ea

    if "envyaml" not in sys.modules:
        envyaml = types.ModuleType("envyaml")
        envyaml.EnvYAML = lambda *args, **kwargs: {}
        sys.modules["envyaml"] = envyaml

    if "lxml" not in sys.modules:
        lxml = types.ModuleType("lxml")
        lxml_etree = types.ModuleType("lxml.etree")
        lxml.etree = lxml_etree
        sys.modules["lxml"] = lxml
        sys.modules["lxml.etree"] = lxml_etree

    if "tqdm" not in sys.modules:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_auto = types.ModuleType("tqdm.auto")
        tqdm_auto.tqdm = lambda *args, **kwargs: args[0] if args else None
        tqdm_mod.auto = tqdm_auto
        tqdm_mod.tqdm = tqdm_auto.tqdm
        sys.modules["tqdm"] = tqdm_mod
        sys.modules["tqdm.auto"] = tqdm_auto


_install_optional_stubs()

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# Tier 1 #4 & #5 + Tier 3 #12 + Tier 4: Vegetation Indices
# ---------------------------------------------------------------------------
def test_vi_expressions_no_int16_overflow():
    from awards.vi import vi_common

    # Previously A=256, B=256 caused np.int16(256)*np.int16(256) == 0 -> masked to 0
    A = np.array([256, 512, 0, 1000], dtype=np.int16)
    B = np.array([256, 128, 0, 3000], dtype=np.int16)
    env = {"numpy": np, "A": A, "B": B}

    ndvi = eval(vi_common.EXPR_NDVI, {"__builtins__": {}}, env)
    assert np.isclose(ndvi[0], 0.0)
    assert np.isclose(ndvi[1], (128 - 512) / (128 + 512))
    assert np.isnan(ndvi[2])  # 0 / 0 -> NaN -> nodata in scale_and_limit
    assert np.isclose(ndvi[3], 0.5)

    ndwi = eval(vi_common.EXPR_NDWI, {"__builtins__": {}}, env)
    assert np.isclose(ndwi[1], (512 - 128) / (512 + 128))
    assert np.isnan(ndwi[2])

    nirv = eval(vi_common.FORMAT_NIRv.format(0.0001), {"__builtins__": {}}, env)
    assert np.isclose(nirv[1], ((128 - 512) / (128 + 512)) * 128 * 0.0001)
    assert np.isclose(nirv[3], 0.5 * 0.3)

    # 4-band IRECI: previously (A*B*C*D)!=0 overflowed int16
    env4 = {
        "numpy": np,
        "A": np.array([256, 1000], dtype=np.int16),
        "B": np.array([256, 2000], dtype=np.int16),
        "C": np.array([512, 4000], dtype=np.int16),
        "D": np.array([512, 5000], dtype=np.int16),
    }
    ireci = eval(vi_common.FORMAT_IRECI.format(0.0001), {"__builtins__": {}}, env4)
    assert np.isclose(ireci[0], (512 - 256) * 0.0001 * 512 / 256)
    assert np.isclose(ireci[1], (5000 - 1000) * 0.0001 * 4000 / 2000)


def test_format_evi_no_6b_int16_overflow():
    from awards.vi import vi_common

    # Previously 6 * np.int16(6000) wrapped to -29536, flipping EVI from +0.0820 to -0.0714
    A = np.array([3000, 3000], dtype=np.int16)  # blue
    B = np.array([6000, 10000], dtype=np.int16)  # red (>= 5462)
    C = np.array([7000, 7000], dtype=np.int16)  # nir
    expr = vi_common.FORMAT_EVI.format(0.0001)
    evi = eval(expr, {"__builtins__": {}}, {"numpy": np, "A": A, "B": B, "C": C})

    expected_0 = 2.5 * (0.7 - 0.6) / (0.7 + 6.0 * 0.6 - 7.5 * 0.3 + 1.0)
    expected_1 = 2.5 * (0.7 - 1.0) / (0.7 + 6.0 * 1.0 - 7.5 * 0.3 + 1.0)
    assert np.isclose(evi[0], expected_0)
    assert np.isclose(evi[1], expected_1)
    assert evi[0] > 0 and evi[1] < 0


def test_expr_rep_uses_re2_minus_re1_and_nan_on_zero_denom():
    from awards.vi import vi_common

    # Frampton et al. (2013): 705 + 35 * (((RE3 + Red)/2 - RE1) / (RE2 - RE1))
    A = np.array([500, 500], dtype=np.int16)    # Red
    B = np.array([1000, 2000], dtype=np.int16)  # RE1
    C = np.array([3000, 2000], dtype=np.int16)  # RE2 (pixel 1 has RE2 == RE1)
    D = np.array([3500, 3500], dtype=np.int16)  # RE3
    rep = eval(vi_common.EXPR_REP, {"__builtins__": {}}, {"numpy": np, "A": A, "B": B, "C": C, "D": D})

    expected_0 = 705.0 + 35.0 * (((3500 + 500) / 2.0 - 1000) / (3000 - 1000))
    assert np.isclose(rep[0], expected_0)
    assert np.isnan(rep[1])  # must NOT return 705


def test_cal_by_arr_helpers_fixed():
    import inspect

    from awards.common import const, gdal_func
    from awards.vi import vi_common

    written = {}
    real_sig = inspect.signature(gdal_func.writeArr2TifWithInfo)

    def _fake_write(*args, **kwargs):
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        written[bound.arguments["outfile"]] = (
            bound.arguments["arr1d"].copy(),
            bound.arguments["noData"],
            bound.arguments["gdal_dtype"],
            bound.arguments["with_overwrite"],
        )

    info = SimpleNamespace(nodata=-9999)
    red = np.array([1000, -9999], dtype=np.int16)
    nir = np.array([3000, 3000], dtype=np.int16)
    swir1 = np.array([2000, 2000], dtype=np.int16)
    swir2 = np.array([1000, 1000], dtype=np.int16)
    blue = np.array([500, 500], dtype=np.int16)

    with patch.object(vi_common.gdal_func, "writeArr2TifWithInfo", side_effect=_fake_write):
        vi_common.cal_swsw_by_arr(info, swir1, swir2, "swsw.tif", with_overwrite=True)
        vi_common.cal_ndvi_by_arr(info, red, nir, "ndvi.tif", with_overwrite=True)
        vi_common.cal_ndwi_by_arr(info, nir, swir1, "ndwi.tif", with_overwrite=True)
        vi_common.cal_nirv_by_arr(info, red, nir, "nirv.tif", with_overwrite=True)
        vi_common.cal_evi_by_arr(info, blue, red, nir, "evi.tif", with_overwrite=True)

    swsw_arr, swsw_nd, _, swsw_ow = written["swsw.tif"]
    assert swsw_nd == const.Int16_NoData and swsw_ow is True
    assert swsw_arr[0] == round((2000 - 1000) / (2000 + 1000) * 10000)

    ndvi_arr, ndvi_nd, _, ndvi_ow = written["ndvi.tif"]
    assert ndvi_nd == const.Int16_NoData and ndvi_ow is True
    assert ndvi_arr[0] == 5000 and ndvi_arr[1] == const.Int16_NoData

    ndwi_arr, ndwi_nd, _, _ = written["ndwi.tif"]
    assert ndwi_nd == const.Int16_NoData
    assert ndwi_arr[0] == 2000

    nirv_arr, nirv_nd, _, _ = written["nirv.tif"]
    assert nirv_nd == const.Int16_NoData
    assert nirv_arr[0] == round(0.5 * 0.3 * 10000)  # 1500 (not 5000 = NDVI!)
    assert nirv_arr[1] == const.Int16_NoData

    evi_arr, evi_nd, _, _ = written["evi.tif"]
    expected_evi = round(2.5 * (0.3 - 0.1) / (0.3 + 6 * 0.1 - 7.5 * 0.05 + 1.0) * 10000)
    assert evi_nd == const.Int16_NoData
    assert evi_arr[0] == expected_evi
    assert evi_arr[1] == const.Int16_NoData


def test_all_vi_band_list_contains_all_12():
    from awards.common import const

    assert len(const.VI_BAND_LIST) == 7
    assert len(const.ALL_VI_BAND_LIST) == 12
    for vi in ("NBR", "NDTI", "NDBI", "NDSI", "IRECI"):
        assert vi in const.ALL_VI_BAND_LIST


# ---------------------------------------------------------------------------
# Tier 1 #1, #2, #3 + Tier 3 #7: Temporal Metrics & nb_util
# ---------------------------------------------------------------------------
def test_calc_met_band_preserves_zero_and_no_view_mutation():
    from awards.common import const
    from awards.metrics.core import metrics

    # Pixel 0 has legitimate 0 values and a missing date (-32768)
    # Pixel 1 has a high block max (9000) that previously mutated Pixel 0's NaN in-place!
    data = np.array(
        [
            [0, 100, 200, 300, -32768],
            [1000, 2000, 3000, 4000, 9000],
            [500, 500, 500, 500, 500],
            [-32768, -32768, -32768, -32768, -32768],
        ],
        dtype=np.int16,
    )
    df = pd.DataFrame(data)
    res = metrics.calc_met_band(df, invalid_data=[const.Int16_NoData], height=2, width=2)

    # Pixel 0 valid values are [0, 100, 200, 300]: smin=100, smax=200, p90=300
    assert res.loc[0, const.M_2ND_MIN] == 100
    assert res.loc[0, const.M_2ND_MAX] == 200
    assert res.loc[0, const.M_P10] == 0  # 0 was NOT treated as NoData!
    # In-place mutation would have injected 9000 into pixel 0's NaN slot; av/std must not see 9000!
    assert res.loc[0, const.M_AV90SMAX] == 250  # mean([200, 300])
    assert res.loc[0, const.M_AV2575] == 150    # mean([100, 200])

    # Pixel 3 is all-NaN -> Int16_NoData everywhere
    assert (res.loc[3] == const.Int16_NoData).all()


def test_vi_ranked_metrics_single_obs_std_no_swap_no_oob():
    from awards.common import const
    from awards.metrics.core import metrics

    # 3 pixels x 5 time steps:
    # Pixel 0: 3 valid VI obs [100, 500, 900, ND, ND] -> p90=900 (idx 2), smax=500 (idx 1) (inverted!)
    # Pixel 1: 5 valid VI obs with identical values -> 1-obs span std must be 0, NOT -32768
    # Pixel 2: ALL-NaN VI while spectral band IS valid -> must NOT OOB-read row[-32768], must emit -32768!
    nd = const.Int16_NoData
    df_vi = pd.DataFrame(
        np.array(
            [
                [100, 500, 900, nd, nd],
                [400, 400, 400, 400, 400],
                [nd, nd, nd, nd, nd],
                [100, 200, 300, 400, 500],
            ],
            dtype=np.int16,
        )
    )
    df_band = pd.DataFrame(
        np.array(
            [
                [10, 50, 90, 999, 888],
                [77, 77, 77, 77, 77],
                [111, 222, 333, 444, 555],
                [10, 20, 30, 40, 50],
            ],
            dtype=np.int16,
        )
    )

    arr_sorted_vi_idx, df_all_idx, _ = metrics.get_band_vi_rank_idx(df_vi, invalid_data=[nd], height=2, width=2)
    res_vi = metrics.calc_met_band_vi_rank_by_idx(
        df_band, arr_sorted_vi_idx, df_all_idx, invalid_data=[nd], vi="NDVI"
    )

    # Pixel 0: p90.NDVI must stay 90 (at VI=900), smax.NDVI must stay 50 (at VI=500) — NOT swapped!
    assert res_vi.loc[0, f"{const.M_P90}.NDVI"] == 90
    assert res_vi.loc[0, f"{const.M_2ND_MAX}.NDVI"] == 50

    # Pixel 1: single-obs span std must be 0, NOT -32768
    assert res_vi.loc[1, f"{const.M_STD90SMAX}.NDVI"] == 0
    assert res_vi.loc[1, f"{const.M_STDSMIN10}.NDVI"] == 0

    # Pixel 2: all-NaN VI -> all 27 VI-ranked outputs must cleanly be Int16_NoData (-32768)
    assert (res_vi.loc[2] == const.Int16_NoData).all()


def test_nb_util_retrieve_val_bounds_check():
    from awards.util import nb_util

    arr = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    idx = np.array([-32768, 5], dtype=np.int64)
    out = nb_util.retrieve_val_by_col_idx(arr, idx)
    assert np.isnan(out[0]) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Tier 1 #6, #7, #8 + Tier 3 #4 + Tier 4: Compositing, Sorting, QA Masking
# ---------------------------------------------------------------------------
def test_chronological_sorting_and_s2_weekly_freq():
    from awards.composite.core.strategy import CompositeFrequency
    from awards.util.rs_file_util import HlsImgUtil, S2CompImgUtil, S2ImgUtil, S2SafeDirUtil

    s2_files = [
        "/d/T14TNL_20220106T172719_NBAR_B04_10m.tif",
        "/d/T14TNL_20220102T172719_NBAR_B04_10m.tif",
        "/d/T14TNL_20220104T172719_NBAR_B04_10m.tif",
    ]
    out_1w = S2ImgUtil.list_by_comp_freq(s2_files, CompositeFrequency.CF_1_Week, 2022, 1)
    assert [Path(p).name.split("_")[1][:8] for p in out_1w] == ["20220102", "20220104", "20220106"]

    s2_safes = [
        "/d/S2B_MSIL2A_20220106T172719_N0400_R126_T14TNL_20220106T211528.SAFE",
        "/d/S2A_MSIL2A_20220102T172719_N0400_R126_T14TNL_20220102T211528.SAFE",
    ]
    out_safes = S2SafeDirUtil.list_by_comp_freq(s2_safes, CompositeFrequency.CF_1_Week, 2022, 1)
    assert out_safes[0].endswith("20220102T211528.SAFE")

    # Mixed L30 + S30 HLS files must sort chronologically across sensors & align with QA files
    hls_band = [
        "/d/HLS.L30.T14TNL.2022005T170000.v2.0.B04.tif",
        "/d/HLS.S30.T14TNL.2022002T170000.v2.0.B04.tif",
        "/d/HLS.L30.T14TNL.2022003T170000.v2.0.B04.tif",
    ]
    hls_qa = [
        "/d/HLS.L30.T14TNL.2022005T170000.v2.0.Qa.tif",
        "/d/HLS.S30.T14TNL.2022002T170000.v2.0.Qa.tif",
        "/d/HLS.L30.T14TNL.2022003T170000.v2.0.Qa.tif",
    ]
    sorted_band = HlsImgUtil.list_by_comp_freq(hls_band, CompositeFrequency.CF_1_Week, 2022, 1)
    sorted_qa = HlsImgUtil.list_by_comp_freq(hls_qa, CompositeFrequency.CF_1_Week, 2022, 1)
    assert [HlsImgUtil.parse_doy(p) for p in sorted_band] == [2, 3, 5]
    assert [HlsImgUtil.parse_doy(p) for p in sorted_qa] == [2, 3, 5]


def test_nb_util_mask_by_qa_on_int16_no_nan_narrowing():
    from awards.composite.core.strategy import CompositeFrequency, MedianComposite
    from awards.util import nb_util

    # Raw int16 input (as Stage 05 previously passed): mixed Clear (1) + HA (2)
    df_int16 = pd.DataFrame(np.array([[2000, 9000], [5000, 6000]], dtype=np.int16))
    df_qa = pd.DataFrame(np.array([[1, 2], [2, 2]], dtype=np.uint8))

    df_msked = nb_util.mask_by_qa_df(df=df_int16, df_qa=df_qa)
    assert np.issubdtype(df_msked.to_numpy().dtype, np.floating)
    assert np.isnan(df_msked.iloc[0, 1])  # NOT -32768!

    comp = MedianComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999])
    vals, idxs = comp.do_composite(df_msked, dtype=np.int16)
    assert vals[0] == 2000 and idxs[0] == 0  # Clear pixel selected; HA ignored
    assert vals[1] == 5000 and idxs[1] == 0  # HA-only retained


def test_nth_max_and_nth_min_composite_indices():
    from awards.composite.core.strategy import CompositeFrequency, NthMaxComposite, NthMinComposite

    df = pd.DataFrame([[10, 50, 30], [90, 20, 40]], columns=[0, 1, 2])
    c_max1 = NthMaxComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999], nth=1)
    vals, idxs = c_max1.do_composite(df, np.int16)
    assert list(vals) == [50, 90]
    assert list(idxs) == [1, 0]  # previously returned [0, 1] (min indices!)

    c_min1 = NthMinComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999], nth=1)
    vals_min, idxs_min = c_min1.do_composite(df, np.int16)
    assert list(vals_min) == [10, 20]
    assert list(idxs_min) == [0, 1]


# ---------------------------------------------------------------------------
# Tier 1 #9 + Tier 3 #8: HLS Thermal & Gap Fill In-Place DOY Mutation
# ---------------------------------------------------------------------------
def test_hls_gap_fill_no_inplace_doy_mutation_and_thermal():
    from awards.common import const
    from awards.common.img import LinearGapFillImgYearsQaSpace
    from awards.composite.core.strategy import Composite, CompositeFrequency, CompositeInterval

    # Test _nb_linear_iterp does not mutate input arrays in place and rounds properly
    arr_pre = np.array([1000.0, 1000.0])
    arr_cur = np.array([2500.0, np.nan])
    arr_nxt = np.array([2000.0, 2000.0])
    arr_pre_doy = np.array([10.0, 10.0])
    arr_nxt_doy = np.array([20.0, 10.0])  # pixel 1 has range_doy == 0 -> must not crash
    arr_meta_idx = np.array([0, -32768], dtype=np.int16)
    arr_meta_doy = np.array([15, -32768], dtype=np.int16)
    arr_target = np.array([True, True])
    arr_pre_yr = np.array([2024, 2024], dtype=np.int16)
    arr_nxt_yr = np.array([2024, 2024], dtype=np.int16)

    orig_doy = arr_meta_doy.copy()
    out_cur, out_idx, out_doy = LinearGapFillImgYearsQaSpace._nb_linear_iterp(
        arr_pre, arr_cur, arr_nxt, arr_pre_doy, arr_nxt_doy, 15,
        arr_meta_idx, arr_meta_doy, arr_target, arr_pre_yr, arr_nxt_yr, 2024,
    )
    assert out_cur[0] == 1500.0
    assert out_idx[0] == const.META_FILL_VALUE
    assert out_doy[0] == const.META_FILL_VALUE
    assert np.array_equal(arr_meta_doy, orig_doy)  # source array untouched!
    assert np.isnan(out_cur[1])  # range_doy == 0 safely skipped

    # Test _is_thermal_band preserves negative Tir1 values in _select_candidates
    dummy = object.__new__(LinearGapFillImgYearsQaSpace)
    dummy.comp = Composite(CompositeFrequency.CF_1_Week, invalid_data=[const.HLS_NO_DATA])
    dummy.info = SimpleNamespace(nodata=const.HLS_NO_DATA)
    dummy.meta_doy_info = SimpleNamespace(nodata=const.Int16_NoData)
    dummy.meta_qa_info = SimpleNamespace(nodata=const.UInt8_NoData)
    dummy.comp_imgs = [SimpleNamespace(band_file="/tmp/HLS.C30.N40W100.CF_1_Week.2024.01.Tir1.tif")]
    assert dummy._is_thermal_band() is True

    df_in = pd.DataFrame({
        f"{const.STR_PRE_IMG}_01": np.array([-1500], dtype=np.int16),
        f"{const.STR_PRE_DOY_IMG}_01": np.array([5], dtype=np.int16),
        f"{const.STR_PRE_QA_IMG}_01": np.array([1], dtype=np.uint8),
        f"{const.STR_PRE_YEAR}_01": np.array([2024], dtype=np.int16),
        f"{const.STR_NXT_IMG}_01": np.array([-500], dtype=np.int16),
        f"{const.STR_NXT_DOY_IMG}_01": np.array([15], dtype=np.int16),
        f"{const.STR_NXT_QA_IMG}_01": np.array([1], dtype=np.uint8),
        f"{const.STR_NXT_YEAR}_01": np.array([2024], dtype=np.int16),
        const.STR_CUR_IMG: np.array([-9999], dtype=np.int16),
        const.STR_CUR_META_DOY_IMG: np.array([-32768], dtype=np.int16),
        const.STR_CUR_META_QA_IMG: np.array([255], dtype=np.uint8),
        const.STR_CUR_META_IDX_IMG: np.array([-32768], dtype=np.int16),
    })
    df_cand = dummy._select_candidates(
        df_in,
        [f"{const.STR_PRE_IMG}_01"], [f"{const.STR_PRE_DOY_IMG}_01"], [f"{const.STR_PRE_QA_IMG}_01"],
        [f"{const.STR_NXT_IMG}_01"], [f"{const.STR_NXT_DOY_IMG}_01"], [f"{const.STR_NXT_QA_IMG}_01"],
        [f"{const.STR_PRE_YEAR}_01"], [f"{const.STR_NXT_YEAR}_01"],
    )
    assert df_cand.loc[0, const.STR_PRE_IMG] == -1500.0
    assert df_cand.loc[0, const.STR_NXT_IMG] == -500.0
    assert bool(df_cand.loc[0, const.STR_TGT]) is True


# ---------------------------------------------------------------------------
# Tier 1 #10, #11, #15: S2 Harmonize, Angles & BRDF
# ---------------------------------------------------------------------------
def test_harmonize_l2a_no_uint16_underflow():
    from awards.basic_process import harmonize_l2a

    captured = []
    with patch.object(harmonize_l2a.func, "mkdir_for_file"), \
         patch.object(harmonize_l2a.func, "run_cmd", side_effect=lambda cmd, shell=True: captured.append(cmd[0])):
        harmonize_l2a.do("in.jp2", "out.tif")

    assert len(captured) == 1
    calc_expr = captured[0].split('--calc="')[1].rstrip('"')
    A = np.array([0, 500, 999, 1000, 1001, 1500, 11000], dtype=np.uint16)
    res = eval(calc_expr, {"__builtins__": {}}, {"numpy": np, "A": A}).astype(np.uint16)
    assert list(res) == [0, 0, 0, 1, 1, 500, 10000]


def test_angle_interp_full_extent_and_azimuth_wrap():
    from awards.s2.brdf import c_factor

    # Linear gradient 0..22 along columns on 23x23 S2 grid -> pixel 10979 should be ~21.96 (NOT 21.0!)
    grid = np.broadcast_to(np.arange(23, dtype=np.float64)[None, :], (23, 23)).copy()
    interp = c_factor.interp2d_as_int(grid, tgt_width=1098, tgt_height=1098, is_azimuth=False)
    assert abs(interp[0, -1] / c_factor.ANGLE_SCALE - 21.95) < 0.05

    # Azimuth seam crossing 358 -> 2 deg: must stay near 0/360, NEVER interpolate through 180!
    az_row = np.linspace(-2.0, 2.0, 23) % 360.0
    az_grid = np.broadcast_to(az_row[None, :], (23, 23)).copy()
    az_interp = c_factor.interp2d_as_int(az_grid, tgt_width=230, tgt_height=230, is_azimuth=True) / c_factor.ANGLE_SCALE
    # Circular distance from 0 deg must stay <= 2.5 deg everywhere
    circ_dist = np.minimum(az_interp, 360.0 - az_interp)
    assert float(circ_dist.max()) < 2.5


def test_brdf_core_calculation_no_int16_wrap_and_nodata():
    from awards.common import const
    from awards.s2.brdf import brdf_correct, c_factor

    param = c_factor.BRDF_PARAMS["B08"]
    # Pixel 0: bright valid (SR=8.0 -> 80000, previously wrapped modulo 65536 into positive [0..10000]!)
    # Pixel 1: masked NoData
    arr_in = np.array([8.0, 0.5], dtype=np.float64)
    arr_sza = np.array([30.0, 30.0], dtype=np.float64)
    arr_saa = np.array([150.0, 150.0], dtype=np.float64)
    arr_vza = np.array([5.0, 5.0], dtype=np.float64)
    arr_vaa = np.array([100.0, 100.0], dtype=np.float64)
    arr_mask = np.array([1, 0], dtype=np.uint8)

    out = brdf_correct.core_calculation(param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask)
    assert out[0] == 32767  # saturated, NOT wrapped into [0, 10000]
    assert out[1] == const.Int16_NoData


# ---------------------------------------------------------------------------
# Tier 1 #12 + Tier 3 #9, #10, #11: Crop ML
# ---------------------------------------------------------------------------
def test_rf_util_validate_df_fillnan_with_nodata():
    from awards.common.const import COL_TGT
    from awards.util import rf_util

    df = pd.DataFrame({
        COL_TGT: [1.0, np.nan, 0.0],
        "f1": [10.0, 20.0, np.nan],
        "f2": [-9999.0, 30.0, 40.0],
    })
    out = rf_util.validate_df_fillnan_with_nodata(df, ["f1", "f2"], fill_nan_value=0, nodata_list=[-9999.0])
    assert len(out) == 2  # NaN target row actually dropped!
    assert out.loc[0, "f2"] == 0
    assert out.loc[2, "f1"] == 0


def test_ml_aggregation_preserves_255_nodata_and_chunk_mode():
    from awards.ml.agg import aggregate
    from awards.ml.agg.param import AggregateInputData

    # Row 0: clear winner class 2 (prob 80 > 30)
    # Row 1: tie prob=60, broken by lower prob_se (class 2 has se=5 < 12)
    # Row 2: all-255 NoData -> MUST stay 255 (NOT class 1!)
    # Row 3: partial 255 -> 255 MUST NOT beat valid prob 40!
    df_prob = pd.DataFrame({1: [30, 60, 255, 255], 2: [80, 60, 255, 40]}, dtype=np.uint8)
    df_se = pd.DataFrame({1: [10, 12, 255, 255], 2: [8, 5, 255, 7]}, dtype=np.uint8)
    inp = AggregateInputData(ids=[1, 2], names=["corn", "soy"], df_pred=None, df_prob=df_prob, df_prob_se=df_se)

    res = aggregate.core_do_aggregation(inp)
    assert list(res[aggregate.COL_MASK]) == [2, 2, 255, 2]
    assert list(res[aggregate.COL_PROB]) == [80, 60, 255, 40]
    assert list(res[aggregate.COL_PROB_SE]) == [8, 5, 255, 7]

    # Also test chunk_mode with small memory limit forcing multiple chunks (previously crashed on chunk 2 KeyError!)
    big_prob = pd.concat([df_prob] * 10, ignore_index=True)
    big_se = pd.concat([df_se] * 10, ignore_index=True)
    big_inp = AggregateInputData(ids=[1, 2], names=["corn", "soy"], df_pred=None, df_prob=big_prob, df_prob_se=big_se)
    res_chunked = aggregate.aggregate_with_chunk(big_inp, is_chunk_mode=True, memory_limit_mb=0.0005)
    assert len(res_chunked) == len(big_prob)
    assert list(res_chunked[aggregate.COL_MASK].iloc[:4]) == [2, 2, 255, 2]


def test_prob_to_class_with_mask_preserves_255():
    from awards.ml.rf import prob_to_class_with_mask

    arr_prob = np.array([80, 30, 255, 255], dtype=np.uint8)
    arr_mask = np.array([1, 2, 255, 1], dtype=np.uint8)
    out = prob_to_class_with_mask.core_prob_to_class_with_mask(arr_prob, arr_mask, [1, 2], [50, 50])
    assert list(out) == [1, 0, 255, 255]


def test_basic_build_model_param_max_features():
    from awards.ml.rf.core import basic

    for raw, expected in [("None", None), ("sqrt", "sqrt"), ("log2", "log2"), ("1.0", 1.0), ("0.5", 0.5), ("20", 20)]:
        args = SimpleNamespace(
            max_depth="None", max_features=raw, min_samples_leaf=5, min_samples_split=5, n_estimators=10, n_jobs=1
        )
        p = basic.build_model_param_from_args(args)
        assert p.max_depth is None
        assert p.max_features == expected


# ---------------------------------------------------------------------------
# Tier 1 #14 + Tier 2 #5, #6: Data Access & STAC Notebook
# ---------------------------------------------------------------------------
def test_csde_lazy_auth_and_empty_query():
    # Importing awards.s2.csde must NEVER invoke input()/getpass()/requests.post!
    with patch("builtins.input", side_effect=AssertionError("input() called at import time")), \
         patch("requests.post", side_effect=AssertionError("token POST called at import time")):
        if "awards.s2.csde" in sys.modules:
            del sys.modules["awards.s2.csde"]
        from awards.s2 import csde

    # Empty query result must not crash with KeyError: 'Name'
    with patch.object(csde, "fetch_all_products", return_value=pd.DataFrame()):
        df = csde.query(["14TNL"], "2024-01-01", "2024-01-02", 2, 50.0)
        assert df.empty


def test_hls_data_access_server_side_tile_filter():
    from awards.hls import data_access

    calls = []
    with patch.object(data_access.earthaccess, "search_data", side_effect=lambda **kw: calls.append(kw) or []):
        data_access.search_granules("HLSS30", "2.0", "2024-01-01", "2024-12-31", tiles=["14TNL", "T14TMK"])

    assert len(calls) == 2
    assert {c["granule_name"] for c in calls} == {"*.T14TMK.*", "*.T14TNL.*"}


def test_stac_notebook_awards_interval_and_is_discrete():
    nb = json.loads((REPO_ROOT / "jupyter" / "GeoTIFF_COG_STAC_Export.ipynb").read_text())
    ns = {"datetime": datetime, "timezone": timezone}
    from calendar import monthrange
    from datetime import timedelta

    ns["monthrange"] = monthrange
    ns["timedelta"] = timedelta

    # Extract and exec awards_interval and is_discrete definitions from notebook cells
    code_blob = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    # Compile only the function definitions we want to verify
    for marker in ("AWARDS_RULES =", "def is_discrete("):
        assert marker in code_blob

    # Execute just the pure helper definitions cleanly
    start_idx = code_blob.index("AWARDS_RULES =")
    end_idx = code_blob.index("paths = sorted(")
    exec(code_blob[start_idx:end_idx], ns)
    disc_start = code_blob.index("def is_discrete(")
    disc_end = code_blob.index("def convert_to_cog(")
    exec(code_blob[disc_start:disc_end], ns)

    awards_interval = ns["awards_interval"]
    is_discrete = ns["is_discrete"]

    # CF_10_Day period 4 = DOY 31..40 -> Jan 31 .. Feb 9 (NOT Feb 1..10 calendar dekad!)
    s, e = awards_interval(2022, "CF_10_Day", 4)
    assert (s.month, s.day) == (1, 31)
    assert (e.month, e.day) == (2, 9)

    # Final period absorbs through Dec 31 (leap & non-leap)
    _, e_36 = awards_interval(2024, "CF_10_Day", 36)
    assert (e_36.month, e_36.day) == (12, 31)
    s_w52, e_w52 = awards_interval(2022, "CF_1_Week", 52)
    assert (s_w52.month, s_w52.day) == (12, 24)
    assert (e_w52.month, e_w52.day) == (12, 31)

    assert is_discrete("MetaQa-Red") is True
    assert is_discrete("CldMsk") is True
    assert is_discrete("AllObs") is True
    assert is_discrete("N40W100.agg.pred") is True
    assert is_discrete("NBAR_B04") is False


def test_metadoy_lookup_no_cascading_january_overwrite():
    from awards.common import const
    from awards.composite.core.serial import _band_basic_comp
    from awards.composite.core.strategy import CompositeFrequency, MedianComposite
    from awards.util import mpi_util

    # 4 granules on DOYs 1, 3, 5, 7 (all doy < 4 or colliding with indices 0..3!)
    # Pixel 0 -> selects idx 0 (DOY 1), Pixel 1 -> selects idx 1 (DOY 3),
    # Pixel 2 -> selects idx 2 (DOY 5), Pixel 3 -> all nodata (-32768)
    nd = const.HLS_NO_DATA
    band_df = pd.DataFrame(
        np.array(
            [
                [1000, nd, nd, nd],
                [nd, 2000, nd, nd],
                [nd, nd, 3000, nd],
                [nd, nd, nd, nd],
            ],
            dtype=np.int16,
        )
    )
    qa_df = pd.DataFrame(
        np.array(
            [
                [1, 255, 255, 255],
                [255, 1, 255, 255],
                [255, 255, 1, 255],
                [255, 255, 255, 255],
            ],
            dtype=np.uint8,
        )
    )
    fake_band_space = SimpleNamespace(
        info=SimpleNamespace(width=2, height=2, nodata=nd, dtype=np.int16),
        read_as_df=lambda **kw: band_df.copy(),
    )
    fake_qa_space = SimpleNamespace(
        info=SimpleNamespace(width=2, height=2, nodata=255, dtype=np.uint8),
        read_as_df=lambda **kw: qa_df.copy(),
    )
    comp = MedianComposite(CompositeFrequency.CF_1_Week, invalid_data=[nd])
    batches = mpi_util.cal_batch_idx_2d_in_rank(1, 1, 1, 1, 0)
    _, _, doy_tups, _ = _band_basic_comp.composite_in_batch(
        fake_band_space, batches, 2, 2, comp, idx_doy_dict={0: 1, 1: 3, 2: 5, 3: 7}, qa_img_space=fake_qa_space
    )
    doy_2d = doy_tups[0][3]
    assert list(doy_2d.ravel()) == [1, 3, 5, const.Int16_NoData]


def test_metrics_non_divisible_batch_size_and_zero_preserved():
    from awards.common import const
    from awards.metrics.core import metrics
    from awards.util import mpi_util

    # 5x5 tile with batch_size=3 -> boundary chunks (3x2), (2x3), (2x2)
    h, w, t = 5, 5, 6
    rng = np.random.default_rng(42)
    cube_vi = rng.integers(0, 5000, size=(t, h, w), dtype=np.int16)
    cube_vi[:, 0, 0] = 0  # legitimate zero values!
    cube_band = rng.integers(0, 5000, size=(t, h, w), dtype=np.int16)

    def _make_space(cube):
        def _read(xoff=0, yoff=0, xsize=w, ysize=h, **kw):
            sl = cube[:, yoff:yoff + ysize, xoff:xoff + xsize]
            return pd.DataFrame(sl.reshape(t, -1).T)

        return SimpleNamespace(
            info=SimpleNamespace(width=w, height=h, nodata=const.Int16_NoData, dtype=np.int16),
            read_as_df=_read,
        )

    vi_space = _make_space(cube_vi)
    band_space = _make_space(cube_band)
    dict_vi_info, _ = metrics.calc_vi_info_dict(vi_space, 3, 3, invalid_data=[const.Int16_NoData])
    batches = mpi_util.cal_batch_idx_2d_in_rank(4, 2, 2, 1, 0)
    band_stats, vi_stats = metrics.calc_metrics_all_in_batch(
        band_space, dict_vi_info, batches, 3, 3, vi="NDVI", with_vi_rank=True
    )
    # All 4 boundary blocks must assemble without ValueError reshape crash
    assert len(band_stats[const.M_P50]) == 4
    assert len(vi_stats[f"{const.M_P50}.NDVI"]) == 4


def test_gen_random_pixels_uses_original_idx_coordinates(tmp_path):
    from awards.common import const
    from awards.ml.rf import gen_random_pixels

    # 4x4 raster: positive class is ONLY at flat indices 10 (row=2, col=2) and 15 (row=3, col=3)
    width, height = 4, 4
    tgt = np.zeros(width * height, dtype=np.uint8)
    tgt[[10, 15]] = 1
    df_full = pd.DataFrame({const.COL_TGT: tgt, "feat1": np.arange(width * height, dtype=np.int16)})

    fake_space = SimpleNamespace(
        info=SimpleNamespace(width=width, height=height, size=width * height, geos=(0.0, 10.0, 0.0, 40.0, 0.0, -10.0), proj=""),
        tile="N40W100",
        train_feats=["feat1"],
        read_as_df=lambda: df_full.copy(),
    )
    out_csv = str(tmp_path / "samples.csv")
    gen_random_pixels._do_it(fake_space, pos_pct=0.1, neg_pct=0.1, out_csv=out_csv, year=2024, tgt_class="corn")
    df_out = pd.read_csv(out_csv)
    pos_rows = df_out[df_out[const.COL_TGT] == 1]
    assert len(pos_rows) == 1
    row_i = int(pos_rows["idx_row"].iloc[0])
    col_i = int(pos_rows["idx_col"].iloc[0])
    orig_idx = int(pos_rows["idx"].iloc[0])
    assert orig_idx in (10, 15)
    assert (row_i, col_i) == (orig_idx // width, orig_idx % width)


def test_mpi_predict_preserves_255_nodata_and_chunk_options():
    from sklearn.ensemble import RandomForestClassifier

    from awards.common import const
    from awards.ml.rf import mpi_predict

    rng = np.random.default_rng(0)
    X_train = rng.integers(0, 1000, size=(40, 3)).astype(np.int16)
    y_train = (X_train[:, 0] > 500).astype(np.uint8)
    clf = RandomForestClassifier(n_estimators=5, random_state=0).fit(X_train, y_train)

    # 4 pixels: pixel 2 is all Int16_NoData -> must output 255 across pred, prob, prob_se!
    nd = const.Int16_NoData
    df_in = pd.DataFrame(
        {
            "f0": [100, 900, nd, 800],
            "f1": [200, 800, nd, 700],
            "f2": [300, 700, nd, 600],
        },
        dtype=np.int16,
    )

    # Test with_prob=True, with_prob_se=True, chunk_mode=False
    y_pred, y_prob, y_se = mpi_predict.pred_with_chunk(
        df_in, ["f0", "f1", "f2"], clf, is_chunk_mode=False, with_prob=True, with_prob_se=True
    )
    assert y_pred[2] == const.UInt8_NoData
    assert y_prob[2] == const.UInt8_NoData
    assert y_se[2] == const.UInt8_NoData
    assert y_pred[0] in (0, 1) and y_prob[1] <= 100

    # Test with_prob=False, with_prob_se=False (previously crashed!)
    y_pred2, y_prob2, y_se2 = mpi_predict.pred_with_chunk(
        df_in, ["f0", "f1", "f2"], clf, is_chunk_mode=True, memory_limit_mb=0.0005, with_prob=False, with_prob_se=False
    )
    assert y_pred2[2] == const.UInt8_NoData
    assert y_prob2 is None and y_se2 is None


def test_hls_preprocess_thermal_limit_range():
    from awards.common import const
    from awards.hls.preprocess import process_one_dir

    # Sub-freezing Tir1 (-1500 = -15 C) preserved when min_val = HLS_NO_DATA + 1, while optical wipes it
    arr = np.array([-9999, -1500, 0, 5000, 12000], dtype=np.int16)
    opt = process_one_dir._limit_range(arr, min_val=0, max_val=10000, nodata=const.HLS_NO_DATA)
    tir = process_one_dir._limit_range(arr, min_val=const.HLS_NO_DATA + 1, max_val=10000, nodata=const.HLS_NO_DATA)
    assert list(opt) == [-9999, -9999, 0, 5000, -9999]
    assert list(tir) == [-9999, -1500, 0, 5000, -9999]


# ---------------------------------------------------------------------------
# Follow-up Audit Fixes (Milestone 0 Regressions + Remaining master Bugs)
# ---------------------------------------------------------------------------
def test_harmonize_l2a_sets_nodata_zero():
    from awards.basic_process import harmonize_l2a

    captured = []
    with patch.object(harmonize_l2a.func, "mkdir_for_file"), \
         patch.object(harmonize_l2a.func, "run_cmd", side_effect=lambda cmd, shell=True: captured.append(cmd[0])):
        harmonize_l2a.do("in.jp2", "out.tif")

    assert "--NoDataValue=0" in captured[0]
    assert "--hideNoData" in captured[0]


def test_s2_angle_azimuth_uint16_no_overflow_and_sparse_interp():
    from awards.s2.brdf import c_factor

    # Sparse grid with <2 valid entries on middle row & internal NaNs must interpolate cleanly
    grid = np.full((5, 5), np.nan, dtype=np.float64)
    grid[0, :] = [10.0, 20.0, np.nan, 40.0, 50.0]
    grid[2, 2] = 30.0  # single valid value in row 2
    grid[4, :] = [10.0, 20.0, 30.0, 40.0, 50.0]
    out = c_factor.interp2d_as_int(grid, tgt_width=10, tgt_height=10, is_azimuth=False)
    assert out.shape == (10, 10)
    assert np.all(out >= 900) and np.all(out <= 5100)

    # Azimuth angles > 327.67 deg (e.g. 355 deg -> 35500) must NOT wrap Int16 and must cast cleanly to UInt16
    az_grid = np.full((23, 23), 355.0, dtype=np.float64)
    az_out = c_factor.interp2d_as_int(az_grid, tgt_width=23, tgt_height=23, is_azimuth=True)
    assert int(az_out[0, 0]) == 35500
    assert int(az_out.astype(np.uint16)[0, 0]) == 35500

    # Non-square nearest_interp2d_as_int must return (tgt_height, tgt_width) and fill NaNs from nearest valid
    ns_grid = np.array([[10.0, np.nan], [30.0, 40.0]], dtype=np.float64)
    nn_out = c_factor.nearest_interp2d_as_int(ns_grid, tgt_width=6, tgt_height=4)
    assert nn_out.shape == (4, 6)
    assert np.all(nn_out > 0)


def test_brdf_core_calculation_rejects_inf_and_rios_edge_cases():
    from awards.common import const
    from awards.s2.brdf import brdf_correct, c_factor, rios_impl_brdf

    param = c_factor.BRDF_PARAMS["B08"]
    arr_in = np.array([np.inf, -np.inf, np.nan, 0.2], dtype=np.float64)
    arr_sza = np.array([30.0, 30.0, 30.0, 30.0], dtype=np.float64)
    arr_saa = np.array([150.0, 150.0, 150.0, 150.0], dtype=np.float64)
    arr_vza = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    arr_vaa = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    arr_mask = np.array([1, 1, 1, 1], dtype=np.uint8)
    out = brdf_correct.core_calculation(param, arr_in, arr_sza, arr_saa, arr_vza, arr_vaa, arr_mask)
    assert list(out[:3]) == [const.Int16_NoData, const.Int16_NoData, const.Int16_NoData]
    assert 0 < out[3] < 10000

    # rios_impl_brdf._cal_average with 1 input must not raise UnboundLocalError
    in_one = SimpleNamespace(imgs=[np.array([[100, 200]], dtype=np.int16)])
    out_one = SimpleNamespace()
    rios_impl_brdf._cal_average(None, in_one, out_one)
    assert np.array_equal(out_one.avg, np.array([[100, 200]], dtype=np.int16))

    # rios_impl_brdf._cal_nbar with 3D (1, H, W) arrays and all-valid/mixed nodata mask
    in_nbar = SimpleNamespace(
        infile=np.array([[[2000, 0]]], dtype=np.uint16),
        sza_file=np.array([[[3000, 3000]]], dtype=np.uint16),
        saa_file=np.array([[[15000, 15000]]], dtype=np.uint16),
        vza_file=np.array([[[500, 500]]], dtype=np.uint16),
        vaa_file=np.array([[[10000, 10000]]], dtype=np.uint16),
    )
    out_nbar = SimpleNamespace()
    other = SimpleNamespace(band="B08", nodata=0)
    rios_impl_brdf._cal_nbar(None, in_nbar, out_nbar, other)
    assert out_nbar.nbar.shape == (1, 1, 2)
    assert out_nbar.nbar.dtype == np.int16
    assert out_nbar.nbar[0, 0, 0] > 0
    assert out_nbar.nbar[0, 0, 1] == const.Int16_NoData


def test_metrics_exact_rank_1valid_tied_quantiles_and_uint16_signed_stats():
    from awards.common import const
    from awards.metrics.core import metrics
    from awards.util import mpi_util

    nd = const.Int16_NoData
    # Pixel 0: ONLY 1 valid VI obs at col 2 -> all VI-ranked stats must read band[2]=777
    # Pixel 1: ALL 5 VI obs tied at 500 while band has [10, 20, 30, 40, 50] -> exact rank spans must NOT collapse!
    # Pixel 2: descending VI [900, 700, 500, 300, 100] with band [100, 200, 300, 400, 500] -> negative amp!
    df_vi = pd.DataFrame(
        np.array(
            [
                [nd, nd, 600, nd, nd],
                [500, 500, 500, 500, 500],
                [900, 700, 500, 300, 100],
                [100, 200, 300, 400, 500],
            ],
            dtype=np.int16,
        )
    )
    df_band = pd.DataFrame(
        np.array(
            [
                [111, 222, 777, 444, 555],
                [10, 20, 30, 40, 50],
                [100, 200, 300, 400, 500],
                [100, 200, 300, 400, 500],
            ],
            dtype=np.int16,
        )
    )
    arr_sorted_vi_idx, df_all_idx, _ = metrics.get_band_vi_rank_idx(df_vi, invalid_data=[nd], height=2, width=2)
    res_vi = metrics.calc_met_band_vi_rank_by_idx(
        df_band, arr_sorted_vi_idx, df_all_idx, invalid_data=[nd], vi="NDVI"
    )

    # Pixel 0 (1 valid obs): p50.NDVI == 777 (previously corrupted to NaN/-32768!)
    assert res_vi.loc[0, f"{const.M_P50}.NDVI"] == 777
    assert res_vi.loc[0, f"{const.M_P10}.NDVI"] == 777
    assert res_vi.loc[0, f"{const.M_P90}.NDVI"] == 777

    # Pixel 1 (all-tied VI): av2575 spans rank indices [1, 2, 3] -> mean([20, 30, 40]) == 30 (NOT collapsed to 10!)
    assert res_vi.loc[1, f"{const.M_AV2575}.NDVI"] == 30
    assert res_vi.loc[1, f"{const.M_P90}.NDVI"] == 50

    # Pixel 2 (band decreases as VI increases): amplitude smax - smin = 200 - 400 = -200 (signed negative!)
    assert res_vi.loc[2, f"{const.M_AMPSMAXSMIN}.NDVI"] == -200
    assert res_vi.loc[2, f"{const.M_AMP7525}.NDVI"] == -200

    # Single-column (T=1) must not crash in _get_arr_smax_smin_numba
    df_1col = pd.DataFrame(np.array([[100], [nd]], dtype=np.int16))
    res_1col = metrics.calc_met_band(df_1col, invalid_data=[nd], height=1, width=2)
    assert res_1col.loc[0, const.M_P50] == 100
    assert res_1col.loc[1, const.M_P50] == nd

    # UInt16 S2 SR input (nodata=0) must still restore metrics as signed np.int16 with -32768 NoData
    cube_sr = np.array([[[100, 0]], [[200, 0]], [[300, 0]], [[400, 0]], [[500, 0]]], dtype=np.uint16)
    cube_vi = np.array([[[900, nd]], [[700, nd]], [[500, nd]], [[300, nd]], [[100, nd]]], dtype=np.int16)

    def _space(cube, nd_val, dt):
        return SimpleNamespace(
            info=SimpleNamespace(width=2, height=1, nodata=nd_val, dtype=dt),
            read_as_df=lambda xoff=0, yoff=0, xsize=2, ysize=1, **kw: pd.DataFrame(
                cube[:, yoff:yoff + ysize, xoff:xoff + xsize].reshape(cube.shape[0], -1).T
            ),
        )

    sr_space = _space(cube_sr, 0, np.uint16)
    vi_space = _space(cube_vi, nd, np.int16)
    dict_vi, _ = metrics.calc_vi_info_dict(vi_space, 1, 2, invalid_data=[nd])
    batches = mpi_util.cal_batch_idx_2d_in_rank(1, 1, 1, 1, 0)
    band_stats, vi_stats = metrics.calc_metrics_all_in_batch(
        sr_space, dict_vi, batches, 1, 2, vi="NDVI", with_vi_rank=True, invalid_data=[0]
    )
    amp_arr = vi_stats[f"{const.M_AMPSMAXSMIN}.NDVI"][0][3]
    p50_arr = band_stats[const.M_P50][0][3]
    assert amp_arr.dtype == np.int16 and p50_arr.dtype == np.int16
    assert amp_arr[0, 0] == -200
    assert amp_arr[0, 1] == const.Int16_NoData
    assert p50_arr[0, 1] == const.Int16_NoData


def test_nb_util_nan_percentile_and_mask_by_qa_clear_nan_preserves_ha():
    from awards.util import nb_util

    # nan_percentile must compile and execute under Numba without interpolation='nearest' crash
    arr = np.array([[10.0, np.nan, 30.0, 50.0], [np.nan, np.nan, np.nan, np.nan]], dtype=np.float64)
    p50 = nb_util.nan_percentile(arr, 50, axis=1)
    assert p50[0] == 30.0
    assert np.isnan(p50[1])

    # Clear-QA entry whose band value is NaN must NOT wipe valid High-Aerosol observation!
    band = np.array([[np.nan, 4200.0]], dtype=np.float64)
    qa = np.array([[1, 2]], dtype=np.uint8)  # col 0 Clear (but NaN band), col 1 HA (valid 4200)
    masked = nb_util.mask_by_qa(band, qa)
    assert np.isnan(masked[0, 0])
    assert masked[0, 1] == 4200.0


def test_composite_strategies_edge_cases():
    from awards.common import const
    from awards.composite.core.strategy import (
        CompositeFrequency,
        MedianComposite,
        NthMaxComposite,
        NthMinComposite,
        SumComposite,
    )

    assert SumComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999]).name == "SumComposite"

    # NthMax/NthMin with NaNs and nth > valid count must return NaN vals & Int16_NoData idxs (no NaN->int UB)
    df = pd.DataFrame([[np.nan, 50.0, np.nan], [np.nan, np.nan, np.nan]], dtype=np.float64)
    c_max2 = NthMaxComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999], nth=2)
    vals, idxs = c_max2.do_composite(df, np.int16)
    assert np.all(np.isnan(vals))
    assert list(idxs) == [const.Int16_NoData, const.Int16_NoData]

    c_min1 = NthMinComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999], nth=1)
    vals_min, idxs_min = c_min1.do_composite(df, np.int16)
    assert vals_min[0] == 50.0 and idxs_min[0] == 1
    assert np.isnan(vals_min[1]) and idxs_min[1] == const.Int16_NoData

    # MedianComposite._nb_composite with all-NaN row must return NaN val & Int16_NoData idx cleanly
    med = MedianComposite(CompositeFrequency.CF_1_Week, invalid_data=[-9999])
    m_vals, m_idxs = med.do_composite(df, np.int16)
    assert m_vals[0] == 50.0 and m_idxs[0] == 1
    assert np.isnan(m_vals[1]) and m_idxs[1] == const.Int16_NoData


def test_ml_edge_cases_empty_nan_se_oob_scorer_and_calibrated_rf(tmp_path):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from awards.common import const
    from awards.ml.agg import aggregate
    from awards.ml.agg.param import AggregateInputData
    from awards.ml.rf import gen_random_pixels, mpi_predict
    from awards.ml.rf.core import basic, custom_rf

    # AggregateInputData __repr__ with None DataFrames
    empty_inp = AggregateInputData(ids=[1, 2], names=["a", "b"], df_pred=None,
                                   df_prob=pd.DataFrame({1: [], 2: []}),
                                   df_prob_se=pd.DataFrame({1: [], 2: []}))
    assert "None" in repr(empty_inp)
    res_empty = aggregate.core_do_aggregation(empty_inp)
    assert len(res_empty) == 0

    # Non-finite SE must map to 255 (not uint8(NaN) == 0)
    nan_se_inp = AggregateInputData(
        ids=[1, 2], names=["a", "b"], df_pred=None,
        df_prob=pd.DataFrame({1: [80.0], 2: [20.0]}),
        df_prob_se=pd.DataFrame({1: [np.nan], 2: [5.0]}),
    )
    res_nan = aggregate.core_do_aggregation(nan_se_inp)
    assert int(res_nan[aggregate.COL_PROB_SE].iloc[0]) == 255

    # basic.oob_scorer must work as a 3-arg sklearn scorer
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=10, oob_score=True, random_state=1).fit(X, y)
    assert basic.oob_scorer(rf, X, y) == rf.oob_score_

    # CalibratedClassifierCV SE must aggregate across all CV folds and preserve n_jobs
    cal = CalibratedClassifierCV(RandomForestClassifier(n_estimators=5, random_state=1, n_jobs=1), cv=3)
    cal.fit(X, y)
    prob, se = custom_rf.pred_prob_with_se(cal, X[:5], with_se=True, parallel=False)
    assert prob.shape == (5,) and se.shape == (5,)
    assert all(c.estimator.n_jobs == 1 for c in cal.calibrated_classifiers_)

    # mpi_predict empty DataFrame must not crash
    p_e, pr_e, se_e = mpi_predict.pred_with_chunk(
        pd.DataFrame({"f0": pd.Series([], dtype=np.int16)}), ["f0"], rf,
        is_chunk_mode=True, with_prob=True, with_prob_se=True,
    )
    assert len(p_e) == 0 and len(pr_e) == 0 and len(se_e) == 0

    # gen_random_pixels with tgt_code=0 and sampling both pos & neg (duplicate index + tgt_code=0 fix!)
    df_full = pd.DataFrame({
        const.COL_TGT: np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8),
        "feat1": np.arange(8, dtype=np.int16),
    })
    fake_space = SimpleNamespace(
        info=SimpleNamespace(width=4, height=2, size=8, geos=(0.0, 10.0, 0.0, 20.0, 0.0, -10.0), proj=""),
        tile="N40W100", train_feats=["feat1"], read_as_df=lambda: df_full.copy(),
    )
    out_csv = str(tmp_path / "sub" / "tgt0.csv")
    gen_random_pixels._do_it(fake_space, pos_pct=0.25, neg_pct=0.25, out_csv=out_csv, tgt_code=0)
    df_out = pd.read_csv(out_csv)
    assert set(df_out[const.COL_TGT].tolist()) == {0, 1}
    assert len(df_out) == 4


def test_util_fixes_ard_comp_func_rs_vrt_data(tmp_path):
    from awards.common import func
    from awards.composite.core.strategy import CompositeFrequency, CompositeInterval
    from awards.util import ard_util, comp_util, data_util, file_util, vrt_util
    from awards.util.rs_file_util import HlsImgUtil, S2CompImgUtil, S2ImgUtil

    ulx, uly, lrx, lry, lat_name, lon_name = ard_util.get_tile_coor("100W_40N")
    assert np.isclose(ulx, -101.0 - 2 * 0.00025)
    assert np.isclose(uly, 41.0 + 2 * 0.00025)
    assert np.isclose(lrx, -100.0 + 2 * 0.00025)
    assert np.isclose(lry, 40.0 - 2 * 0.00025)
    assert lat_name == "40N" and lon_name == "100W"

    with pytest.raises(ValueError):
        comp_util.get_composite_frequency_by_str("INVALID")
    with pytest.raises(ValueError):
        comp_util.get_comp_intervals(
            CompositeInterval(2023, 1, CompositeFrequency.CF_1_Week),
            CompositeInterval(2022, 52, CompositeFrequency.CF_1_Week),
        )
    # CompositeInterval must be hashable (used in sets/dicts during gap-fill interval lookup)
    ci_a = CompositeInterval(2022, 1, CompositeFrequency.CF_1_Week)
    ci_b = CompositeInterval(2022, 1, CompositeFrequency.CF_1_Week)
    assert ci_a == ci_b and hash(ci_a) == hash(ci_b) and ci_b in {ci_a}

    # func.mkdir_for_file on bare filename and func.rmdir on directory
    func.mkdir_for_file("bare_filename.tif")
    d = tmp_path / "dir_to_rm"
    d.mkdir()
    (d / "a.txt").write_text("x")
    func.rmdir(str(d))
    assert not d.exists()

    assert file_util.read_file_to_arr(None) == []
    txt = tmp_path / "lines.txt"
    txt.write_text("\n  # indented comment\nline1\n  line2  \n")
    assert file_util.read_lines(str(txt)) == ["line1", "line2"]

    assert HlsImgUtil.parse_granule("/d/HLS.L30.T14TNL.2022005T170000.v2.0.Fmask.tif") == "HLS.L30.T14TNL.2022005T170000.v2.0"
    assert S2ImgUtil.parse_simple_band_name("NBAR_NDVI") == "NBAR_NDVI"
    assert S2ImgUtil.parse_simple_band_name("B04_10m") == "B04"
    assert S2ImgUtil.parse_simple_band_name("NBAR_B8A_10m") == "NBAR_B8A"
    assert S2ImgUtil.parse_simple_band_name("AllObs") == "AllObs"
    assert S2CompImgUtil.parse_comp_interval_suffix("S2.51TYN.CF_1_Month.10m.2019.04.B02.tif") == (
        "CF_1_Month.10m.2019.04.B02.tif", "2019.04", "CF_1_Month.10m.2019.04"
    )
    assert S2CompImgUtil.parse_comp_interval_suffix("51TYN.CF_1_Month.10m.2019.04.B02.tif") == (
        "CF_1_Month.10m.2019.04.B02.tif", "2019.04", "CF_1_Month.10m.2019.04"
    )

    # data_util.get_arr_nmax_nmin when n_cols < nth
    df_small = pd.DataFrame([[5.0], [10.0]])
    nmax, nmin, nmax_idx, nmin_idx = data_util.get_arr_nmax_nmin(df_small, nth=2)
    assert np.all(np.isnan(nmax)) and np.all(np.isnan(nmin))
    assert list(nmax_idx) == [-1, -1] and list(nmin_idx) == [-1, -1]

    # vrt_util pixel fn emits nodata for all-masked pixels and maps "byte" -> "uint8"
    px_code = vrt_util.get_resample("average", minVal=0, maxVal=10000, dtype="byte", nodata=255)
    assert "'uint8'" in px_code
    ns_vrt = {}
    exec(px_code, ns_vrt)
    out_ar = np.zeros((1, 2), dtype=np.uint8)
    ns_vrt["average"]([np.array([[10, 255]], dtype=np.uint8), np.array([[20, 255]], dtype=np.uint8)],
                      out_ar, 0, 0, 2, 1, 2, 1, 0, None)
    assert out_ar[0, 0] == 15 and out_ar[0, 1] == 255


def test_linear_gap_fill_img_space_missing_intermediate_intervals():
    from awards.common import const
    from awards.common.img import LinearGapFillImgSpace
    from awards.composite.core.strategy import Composite, CompositeFrequency

    # Simulate intervals [1, 2, 4, 5] (interval 3 missing!)
    dummy = object.__new__(LinearGapFillImgSpace)
    comp = Composite(CompositeFrequency.CF_1_Week, invalid_data=[const.Zero])
    dummy.comp_rule = comp.rule
    dummy.comp = comp
    dummy.intervals = [1, 2, 4, 5]
    dummy.min_valid_interval = 1
    dummy.max_valid_interval = 5
    dummy.info = SimpleNamespace(nodata=const.Zero)
    dummy.meta_doy_info = SimpleNamespace(nodata=const.Int16_NoData)

    cols = {}
    for k in [1, 2, 4, 5]:
        cols[f"val_img_{k:02d}"] = np.array([1000 * k if k != 2 else 0], dtype=np.int16)
        cols[f"doy_img_{k:02d}"] = np.array([7 * k if k != 2 else -32768], dtype=np.int16)
        cols[f"idx_img_{k:02d}"] = np.array([0 if k != 2 else -32768], dtype=np.int16)
    df_all = pd.DataFrame(cols)
    df_sub, pre_c, pre_d, nxt_c, nxt_d = dummy._build_df_of_interval(df_all, tgt_interval=2)
    assert pre_c == [f"{const.STR_PRE_IMG}_01"]
    assert nxt_c == [f"{const.STR_NXT_IMG}_02", f"{const.STR_NXT_IMG}_03"]  # interval 3 skipped without KeyError!
    assert df_sub[pre_c[0]].iloc[0] == 1000
    assert df_sub[nxt_c[0]].iloc[0] == 4000
    assert df_sub[nxt_c[1]].iloc[0] == 5000


def test_stac_notebook_3digit_daily_period():
    import re
    from calendar import monthrange
    from datetime import timedelta

    nb = json.loads((REPO_ROOT / "jupyter" / "GeoTIFF_COG_STAC_Export.ipynb").read_text())
    code_blob = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    ns = {"re": re, "datetime": datetime, "timezone": timezone, "monthrange": monthrange, "timedelta": timedelta}
    start_idx = code_blob.index("NAME_RE =")
    end_idx = code_blob.index("paths = sorted(")
    exec(code_blob[start_idx:end_idx], ns)

    parsed = ns["parse_awards_name"](Path("HLS.N40W100.CF_1_Day.30m.2024.250.Red.tif"))
    assert parsed is not None and parsed["period"] == 250
    s_leap, _ = ns["awards_interval"](2024, "CF_1_Day", 366)
    assert (s_leap.month, s_leap.day) == (12, 31)
    with pytest.raises(ValueError):
        ns["awards_interval"](2023, "CF_1_Day", 366)


def test_mpi_util_tag_bounds_and_idle_ranks():
    from awards.util import mpi_util

    # Tags must stay strictly bounded below MPI's guaranteed TAG_UB >= 32767 (OpenMPI+UCX caps at 2^23 - 1)
    for text in (
        "mpi_deg_tiling_comp.ValidObs",
        "mpi_deg_tiling_comp.AllObs",
        "obs_img_space.ValidObs",
        "doy_img_space",
        "band_img_space",
        "core_mpi_band",
    ):
        tag = mpi_util.gen_int_from_text(text)
        assert isinstance(tag, int) and 0 <= tag < 16384
        assert mpi_util.gen_int_from_text(text) == tag

    # rank_size > n_batch must gracefully idle excess ranks with integer-typed empty arrays
    items = np.array(["granule_0"], dtype=object)
    for rr in (False, True):
        r0 = mpi_util.cal_batch_idx_in_rank(1, 3, 0, with_round_robin=rr)
        r1 = mpi_util.cal_batch_idx_in_rank(1, 3, 1, with_round_robin=rr)
        r2 = mpi_util.cal_batch_idx_in_rank(1, 3, 2, with_round_robin=rr)
        assert list(items[r0]) == ["granule_0"]
        assert list(items[r1]) == []
        assert list(items[r2]) == []

    b0 = mpi_util.cal_batch_idx_2d_in_rank(1, 1, 1, 3, 0)
    b1 = mpi_util.cal_batch_idx_2d_in_rank(1, 1, 1, 3, 1)
    assert len(b0) == 1 and b0[0].idx == 0
    assert b1 == []



