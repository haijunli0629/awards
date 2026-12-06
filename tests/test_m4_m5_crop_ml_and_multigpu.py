from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import Affine
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier

from awards.common import const
from awards.compute import (
    FlatForest,
    aggregate_crop_probabilities,
    compute_all_metrics,
    predict_rf_proba_with_se,
    predict_rf_raster,
    prob_to_class_with_mask,
)
from awards.io.cog_writer import write_cog
from awards.pipelines import (
    aggregate_crop_maps,
    available_devices,
    load_feature_cube_from_metric_cogs,
    predict_crop_tile,
    run_hls_tiles_parallel,
    run_s2_pipeline,
    run_tiles_parallel,
    sample_training_pixels,
    train_crop_rf,
)
from test_m2_compute_and_hls_pipeline import _build_synthetic_hls_raw
from test_m3_s2_brdf_cloud_and_pipeline import _build_synthetic_s2_safes

REPO_ROOT = Path(__file__).resolve().parents[1]


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def _parallel_metrics_worker(seed: int, device_str: str) -> tuple[int, str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sr = rng.integers(300, 5000, size=(26, 40, 40), dtype=np.int16)
    vi = rng.integers(1000, 9000, size=(26, 40, 40), dtype=np.int16)
    m, _ = compute_all_metrics(sr, vi, device=device_str, tile_chunk_rows=20)
    return seed, device_str, m.cpu().numpy()


def _crashing_worker(item: int, device_str: str) -> int:
    if item == 1:
        os._exit(137)
    return item


@pytest.mark.parametrize("dev_str", _available_devices())
@pytest.mark.parametrize("compile_mode", [None, "default"])
def test_flat_rf_welford_exact_parity_vs_sklearn(dev_str: str, compile_mode: str | None):
    from fixtures import _oracle_rf_proba_with_se

    X, y = make_classification(
        n_samples=1200,
        n_features=24,
        n_informative=12,
        n_redundant=4,
        random_state=42,
    )
    X_tr, y_tr = X[:800].astype(np.float32), y[:800].astype(np.uint8)
    X_te = X[800:].astype(np.float32)

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=7, n_jobs=2).fit(X_tr, y_tr)
    X_te_edge = X_te.copy()
    t0 = rf.estimators_[0].tree_
    for r in range(min(8, t0.node_count)):
        if t0.feature[r] >= 0:
            X_te_edge[r, t0.feature[r]] = np.float32(t0.threshold[r])

    oracle_prob, oracle_se = _oracle_rf_proba_with_se(rf, X_te_edge, tgt_class_code=1)
    v2_prob, v2_se = predict_rf_proba_with_se(
        rf,
        X_te_edge,
        tgt_class_code=1,
        with_se=True,
        pixel_batch_size=137,
        tree_batch_size=19,
        device=dev_str,
        compile_mode=compile_mode,
        return_numpy=True,
    )
    assert np.max(np.abs(v2_prob - oracle_prob)) < 1e-6, f"[{dev_str}] Max prob diff: {np.max(np.abs(v2_prob - oracle_prob))}"
    assert np.max(np.abs(v2_se - oracle_se)) < 1e-6, f"[{dev_str}] Max SE diff: {np.max(np.abs(v2_se - oracle_se))}"

    # Verify FlatForest directly (including MPS float32 threshold flooring!)
    flat_f = FlatForest.from_sklearn(rf, tgt_class_code=1, device=dev_str)
    ff_prob, ff_se = predict_rf_proba_with_se(
        flat_f,
        X_te_edge,
        with_se=True,
        pixel_batch_size=137,
        tree_batch_size=19,
        compile_mode=compile_mode,
        return_numpy=True,
    )
    assert np.max(np.abs(ff_prob - oracle_prob)) < 1e-6
    assert np.max(np.abs(ff_se - oracle_se)) < 1e-6

    # Mismatched tgt_class_code on pre-compiled FlatForest must raise ValueError
    with pytest.raises(ValueError, match="tgt_class_code"):
        predict_rf_proba_with_se(flat_f, X_te_edge[:4], tgt_class_code=0)

    X_nan = X_te_edge[:20].copy()
    X_nan[0, 3] = np.nan
    X_nan[5, 11] = np.inf
    p_sk, se_sk = predict_rf_proba_with_se(rf, X_nan, device=dev_str, compile_mode=compile_mode, return_numpy=True)
    p_ff, se_ff = predict_rf_proba_with_se(flat_f, X_nan, compile_mode=compile_mode, return_numpy=True)
    assert np.max(np.abs(p_sk - p_ff)) < 1e-6 and np.max(np.abs(se_sk - se_ff)) < 1e-6
    p_emp, se_emp = predict_rf_proba_with_se(rf, np.empty((0, 24), dtype=np.float32), device=dev_str, return_numpy=True)
    assert p_emp.shape == (0,) and se_emp.shape == (0,)

    cube = X_te_edge[:64].T.reshape(24, 8, 8)
    r_sk = predict_rf_raster(rf, cube, device=dev_str, compile_mode=compile_mode)
    r_ff = predict_rf_raster(flat_f, cube, compile_mode=compile_mode)
    for a, b in zip(r_sk, r_ff):
        assert torch.equal(a.cpu(), b.cpu())

    v2_prob_only, v2_se_zero = predict_rf_proba_with_se(
        rf, X_te_edge, with_se=False, device=dev_str, return_numpy=True
    )
    assert np.max(np.abs(v2_prob_only - oracle_prob)) < 1e-6
    assert np.all(v2_se_zero == 0.0)


@pytest.mark.parametrize("dev_str", _available_devices())
@pytest.mark.parametrize("cal_method", ["sigmoid", "isotonic"])
def test_calibrated_rf_binary_both_classes_and_multiclass(dev_str: str, cal_method: str):
    from fixtures import _oracle_rf_proba_with_se

    # 1) Binary CalibratedClassifierCV: test BOTH positive class (1) AND negative class (0)!
    X, y = make_classification(n_samples=600, n_features=16, n_informative=8, random_state=99)
    X_tr, y_tr = X[:400].astype(np.float32), y[:400].astype(np.uint8)
    X_te = X[400:].astype(np.float32)

    base = RandomForestClassifier(n_estimators=40, max_depth=8, random_state=11, n_jobs=2)
    cal = CalibratedClassifierCV(base, method=cal_method, cv=3).fit(X_tr, y_tr)
    sk_proba = cal.predict_proba(X_te)

    tol = 1e-5 if (dev_str == "mps" and cal_method == "isotonic") else 1e-6
    for tgt_cls in (0, 1):
        _, oracle_se = _oracle_rf_proba_with_se(cal, X_te, tgt_class_code=tgt_cls)
        p_out, se_out = predict_rf_proba_with_se(
            cal, X_te, tgt_class_code=tgt_cls, with_se=True, pixel_batch_size=90, tree_batch_size=15,
            device=dev_str, return_numpy=True,
        )
        assert np.max(np.abs(p_out - sk_proba[:, tgt_cls])) < tol, f"[{dev_str}/{cal_method}/cls={tgt_cls}]"
        assert np.max(np.abs(se_out - oracle_se)) < 1e-6

        cal_ff = FlatForest.from_sklearn(cal, tgt_class_code=tgt_cls, device=dev_str)
        ff_p, ff_se = predict_rf_proba_with_se(
            cal_ff, X_te, tgt_class_code=tgt_cls, with_se=True, pixel_batch_size=90, tree_batch_size=15,
            return_numpy=True,
        )
        assert np.max(np.abs(ff_p - sk_proba[:, tgt_cls])) < tol
        assert np.max(np.abs(ff_se - oracle_se)) < 1e-6

    # 2) Multiclass (K=3) CalibratedClassifierCV: MUST apply cross-class normalization!
    Xm, ym = make_classification(
        n_samples=600, n_features=12, n_informative=8, n_classes=3, n_clusters_per_class=1, random_state=77
    )
    Xm_tr, ym_tr = Xm[:420].astype(np.float32), ym[:420].astype(np.uint8)
    Xm_te = Xm[420:].astype(np.float32)
    cal_mc = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=30, max_depth=6, random_state=5, n_jobs=2),
        method=cal_method,
        cv=3,
    ).fit(Xm_tr, ym_tr)
    sk_mc_proba = cal_mc.predict_proba(Xm_te)

    for tgt_cls in (0, 1, 2):
        p_mc, _ = predict_rf_proba_with_se(cal_mc, Xm_te, tgt_class_code=tgt_cls, device=dev_str, return_numpy=True)
        assert np.max(np.abs(p_mc - sk_mc_proba[:, tgt_cls])) < tol, f"Multiclass [{dev_str}/{cal_method}/cls={tgt_cls}]"
        ff_mc = FlatForest.from_sklearn(cal_mc, tgt_class_code=tgt_cls, device=dev_str)
        ff_p_mc, _ = predict_rf_proba_with_se(ff_mc, Xm_te, tgt_class_code=tgt_cls, return_numpy=True)
        assert np.max(np.abs(ff_p_mc - sk_mc_proba[:, tgt_cls])) < tol


def test_rf_infer_safety_guards():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=3)
    X_f = X.astype(np.float32)

    # Non-forest ensembles (AdaBoost, Bagging) must be rejected instead of returning garbage!
    ada = AdaBoostClassifier(n_estimators=5, random_state=0).fit(X_f, y)
    bag = BaggingClassifier(n_estimators=5, random_state=0).fit(X_f, y)
    for bad_est in (ada, bag):
        with pytest.raises(TypeError, match="Unsupported model type"):
            predict_rf_proba_with_se(bad_est, X_f[:5], device="cpu")

    rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X_f, y)
    # Feature count mismatch must be caught even on all-NoData cubes
    all_nd_bad = np.full((4, 3, 3), const.Int16_NoData, dtype=np.int16)
    with pytest.raises(ValueError, match="features"):
        predict_rf_raster(rf, all_nd_bad, device="cpu")

    # Unsigned uint8 zero features must NOT be treated as -32768 NoData (no int wraparound!)
    zero_u8 = np.zeros((6, 2, 2), dtype=np.uint8)
    pred_u8, prob_u8, _ = predict_rf_raster(rf, zero_u8, feature_nodata=-32768, device="cpu")
    assert torch.all(pred_u8 != 255) and torch.all(prob_u8 != 255)


@pytest.mark.parametrize("dev_str", _available_devices())
def test_crop_aggregation_and_threshold_mask_oracle(dev_str: str):
    class_ids = [1, 5, 24]
    probs_np = np.array(
        [
            [80, 70, 70, 255, 255, 45, 60],
            [30, 70, 70, 65,  255, 20, 40],
            [10, 50, 20, 255, 255, 10, 10],
        ],
        dtype=np.uint8,
    )
    ses_np = np.array(
        [
            [5,  12, 8, 255, 255, 6, 4],
            [9,  4,  8, 7,   255, 9, 7],
            [3,  2,  5, 255, 255, 3, 2],
        ],
        dtype=np.uint8,
    )

    cls_t, p_t, se_t = aggregate_crop_probabilities(probs_np, ses_np, class_ids, device=dev_str)
    # Pixel 0: cls 1 (80>30>10), Pixel 1: prob tie 70==70 -> smaller SE (4<12 -> cls 5),
    # Pixel 2: prob+SE tie (70,8) -> first class (cls 1), Pixel 3: partial NoData -> cls 5,
    # Pixel 4: all NoData -> 255, Pixel 5: cls 1 (45), Pixel 6: cls 1 (60)
    assert cls_t.cpu().numpy().tolist() == [1, 5, 1, 5, 255, 1, 1]
    assert p_t.cpu().numpy().tolist() == [80, 70, 70, 65, 255, 45, 60]
    assert se_t.cpu().numpy().tolist() == [5, 4, 8, 7, 255, 6, 4]

    thresholds = [50, 50, 50]
    masked = prob_to_class_with_mask(p_t, cls_t, class_ids, thresholds, device=dev_str).cpu().numpy()
    assert masked.tolist() == [1, 5, 1, 5, 255, 0, 1]

    # Regression: non-cascading other_class_id + float NaN -> 255 + validation guards
    casc = prob_to_class_with_mask(
        torch.tensor([30.0, float("nan")], dtype=torch.float32, device=dev_str),
        torch.tensor([1, 1], dtype=torch.uint8, device=dev_str),
        class_ids=[1, 2],
        prob_thresholds=[50, 80],
        other_class_id=2,
        device=dev_str,
    ).cpu().numpy()
    # Pixel 0 reassigned 1 -> 2 must stay 2 (not re-matched by class 2); pixel 1 NaN -> 255
    assert casc.tolist() == [2, 255]
    with pytest.raises(ValueError):
        prob_to_class_with_mask(p_t, cls_t, [1], [-1], device=dev_str)


def test_crop_ml_spatial_validation_multiclass_and_thresholds(tmp_path: Path):
    tf1 = Affine.translation(-100.0, 41.0) * Affine.scale(0.001, -0.001)
    tf2 = Affine.translation(-99.0, 41.0) * Affine.scale(0.001, -0.001)
    c1 = write_cog(tmp_path / "b1.tif", np.full((1, 8, 8), 1000, dtype=np.int16), transform=tf1, crs=4326, nodata=-32768, band_names=["p50"], blocksize=64)
    c2_shift = write_cog(tmp_path / "b2.tif", np.full((1, 8, 8), 2000, dtype=np.int16), transform=tf2, crs=4326, nodata=-32768, band_names=["p50"], blocksize=64)
    c3_crs = write_cog(tmp_path / "b3.tif", np.full((1, 8, 8), 2000, dtype=np.int16), transform=tf1, crs=32614, nodata=-32768, band_names=["p50"], blocksize=64)

    with pytest.raises(ValueError, match="spatial grid"):
        load_feature_cube_from_metric_cogs({"A": c1, "B": c2_shift})
    with pytest.raises(ValueError, match="spatial grid"):
        load_feature_cube_from_metric_cogs({"A": c1, "B": c3_crs})

    # Train on arbitrary binary labels (5, 24) and multiclass (1, 5, 24) without crashing; valid JSON (no NaN)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(90, 4)).astype(np.float32)
    y_bin = np.array([5] * 45 + [24] * 45, dtype=np.uint8)
    res_bin = train_crop_rf(X, y_bin, feature_names=["f1", "f2", "f3", "f4"], n_estimators=20, outdir=tmp_path / "m_bin", model_name="soy_wheat")
    assert res_bin.metrics_path is not None
    json.loads(res_bin.metrics_path.read_text(encoding="utf-8"))  # valid strict JSON

    y_mc = np.array([1] * 30 + [5] * 30 + [24] * 30, dtype=np.uint8)
    res_mc = train_crop_rf(X, y_mc, feature_names=["f1", "f2", "f3", "f4"], n_estimators=20)
    assert 0.0 <= res_mc.test_f1 <= 1.0

    # Reject accidental [0, 1] fraction in class_thresholds
    with pytest.raises(ValueError, match="integer percentages"):
        aggregate_crop_maps({1: c1}, tmp_path / "agg_bad", class_thresholds={1: 0.5})  # type: ignore[dict-item]


def test_end_to_end_raw_s2_to_crop_ml_map_cpu_gpu_and_cli(tmp_path: Path):
    import pystac
    from rio_cogeo.cogeo import cog_validate

    s2_root, shp_path, csv_path = _build_synthetic_s2_safes(tmp_path)

    ard_dev = "cuda" if torch.cuda.is_available() else "cpu"
    s2_res = run_s2_pipeline(
        deg_tile="N40W100",
        start="2022.13",
        end="2022.17",
        indir=s2_root,
        outdir=tmp_path / "s2_ard",
        tile_join_csv=csv_path,
        ref_shp=shp_path,
        frequency="10d",
        resolution=0.0005,
        bands=["B02", "B03", "B04", "B08", "B11", "B12"],
        vi_list=["NDVI", "NDWI", "SWSW"],
        vi_rank_band="NDVI",
        metrics_bands=["NBAR_B08", "NBAR_B11", "NBAR_B12", "NDVI"],
        cloud_backend="scl_only",
        device=ard_dev,
        cache_dir=tmp_path / "lut_cache",
    )

    with rasterio.open(s2_res.metric_cogs["NBAR_B08"]) as ds:
        b08_p50 = ds.read(ds.descriptions.index("p50") + 1)
    valid = b08_p50 != const.Int16_NoData
    true_cls = np.full(b08_p50.shape, 255, dtype=np.uint8)
    true_cls[valid & (b08_p50 > 5000)] = 1
    true_cls[valid & (b08_p50 >= 3000) & (b08_p50 <= 5000)] = 2
    true_cls[valid & (b08_p50 < 3000)] = 0

    corn_lbl = np.where(true_cls == 255, 255, (true_cls == 1).astype(np.uint8))
    soy_lbl = np.where(true_cls == 255, 255, (true_cls == 2).astype(np.uint8))

    feats = [
        "NBAR_B08.p50", "NBAR_B08.smax", "NBAR_B08.av90smax",
        "NBAR_B11.p50", "NBAR_B11.p50.NDVI",
        "NBAR_B12.p50", "NDVI.p50", "NDVI.smax",
    ]

    X_corn, y_corn, f_names = sample_training_pixels(s2_res.metric_cogs, corn_lbl, feature_names=feats)
    X_soy, y_soy, _ = sample_training_pixels(s2_res.metric_cogs, soy_lbl, feature_names=feats)

    tr_corn = train_crop_rf(
        X_corn, y_corn, feature_names=f_names, n_estimators=60,
        outdir=tmp_path / "models", model_name="corn_rf", random_state=42, n_jobs=2,
    )
    tr_soy = train_crop_rf(
        X_soy, y_soy, feature_names=f_names, n_estimators=60, calibrate=True, calibration_cv=2,
        outdir=tmp_path / "models", model_name="soy_cal_rf", random_state=42, n_jobs=2,
    )
    assert tr_corn.test_accuracy >= 0.95 and tr_soy.test_accuracy >= 0.95
    assert tr_corn.model_path is not None and tr_corn.model_path.is_file()
    assert tr_soy.model_path is not None and tr_soy.model_path.is_file()

    agg_by_dev = {}
    for dev_str in _available_devices():
        pred_dir = tmp_path / f"pred_{dev_str}"
        pred_corn = predict_crop_tile(
            tr_corn.model_path,
            s2_res.metric_cogs,
            pred_dir,
            model_name="corn",
            device=dev_str,
            compile_mode="default" if dev_str == "cuda" else None,
            validate_cog=True,
        )
        pred_soy = predict_crop_tile(
            tr_soy.model_path,
            s2_res.metric_cogs,
            pred_dir,
            model_name="soy",
            device=dev_str,
            validate_cog=True,
        )
        # Regression: writing corn + soy into SAME pred_dir merges STAC catalog cleanly (both items present!)
        pred_cat = pystac.Catalog.from_file(str(pred_soy.stac_catalog))
        assert sorted(it.id for it in pred_cat.get_items(recursive=True)) == ["crop_pred-corn", "crop_pred-soy"]

        agg = aggregate_crop_maps(
            {1: pred_corn, 2: pred_soy},
            tmp_path / f"agg_{dev_str}",
            class_thresholds={1: 50, 2: 50},
            out_name="N40W100_crop_map",
            device=dev_str,
            validate_cog=True,
        )
        agg_by_dev[dev_str] = agg

        ok, errs, _ = cog_validate(str(agg.cog_path))
        assert ok, f"Invalid crop map COG: {errs}"
        assert agg.stac_catalog is not None and agg.stac_catalog.is_file()
        cat = pystac.Catalog.from_file(str(agg.stac_catalog))
        assert len(list(cat.get_items(recursive=True))) == 1

        with rasterio.open(agg.cog_path) as ds:
            assert ds.compression.name.upper() == "ZSTD"
            assert ds.nodata == 255
            assert ds.descriptions == ("class_id", "prob", "prob_se", "class_masked")
            cls_masked = ds.read(4)
            assert np.all(cls_masked[true_cls == 255] == 255)
            acc = float(np.mean(cls_masked[valid] == true_cls[valid]))
            assert acc >= 0.95, f"[{dev_str}] Crop map accuracy too low: {acc:.3f}"

    for dev_str, agg_dev in agg_by_dev.items():
        if dev_str == "cpu":
            continue
        with rasterio.open(agg_by_dev["cpu"].cog_path) as dc, rasterio.open(agg_dev.cog_path) as dg:
            assert np.array_equal(dc.read(), dg.read()), f"Crop ML CPU vs {dev_str} mismatch!"

    # CLI precedence regression: CLI --model_name and --mode MUST override YAML values!
    cli_pred_dir = tmp_path / "cli_pred"
    cfg_yml = tmp_path / "crop_ml.yaml"
    cfg_yml.write_text(
        "\n".join([
            "mode: aggregate",
            "model_name: from_yaml_should_be_overridden",
            "device: cpu",
            f"model: {tr_corn.model_path}",
            f"outdir: {cli_pred_dir}",
        ]),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable, "script/ml/run_crop_ml.py",
            "--config", str(cfg_yml),
            "--mode", "predict",
            "--model_name", "corn_cli",
            "--metric_cogs",
            f"NBAR_B08={s2_res.metric_cogs['NBAR_B08']}",
            f"NBAR_B11={s2_res.metric_cogs['NBAR_B11']}",
            f"NBAR_B12={s2_res.metric_cogs['NBAR_B12']}",
            f"NDVI={s2_res.metric_cogs['NDVI']}",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"run_crop_ml.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert (cli_pred_dir / "corn_cli.pred.tif").is_file()


def test_multi_gpu_and_multi_tile_parallel_runner(tmp_path: Path):
    devs = available_devices("auto")
    assert len(devs) >= 1
    assert available_devices("CPU") == ("cpu",)
    assert available_devices("cuda:0, cuda:1") == ("cuda:0", "cuda:1")

    seeds = [101, 202, 303, 404]
    workers = len(devs) if len(devs) > 1 else 2
    par = run_tiles_parallel(seeds, _parallel_metrics_worker, devices=devs, max_workers=workers)

    assert len(par.results) == 4
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        assert len(set(par.devices_used)) == min(4, torch.cuda.device_count())

    for i, seed in enumerate(seeds):
        got_seed, _dev, got_arr = par.results[i]
        assert got_seed == seed
        _, _, ref_arr = _parallel_metrics_worker(seed, "cpu")
        assert np.array_equal(got_arr, ref_arr), f"Parallel mismatch for seed {seed}"

    # Regression: sudden worker death (SIGKILL / os._exit) must raise promptly, NEVER hang!
    with pytest.raises(RuntimeError, match="terminated unexpectedly"):
        run_tiles_parallel([0, 1, 2], _crashing_worker, devices="cpu", max_workers=2)

    # Regression: duplicate deg_tiles and reserved hls_kwargs rejected upfront
    with pytest.raises(ValueError, match="Duplicate deg_tile"):
        run_hls_tiles_parallel(["N40W100", "n40w100"], "2022.01", "2022.02", tmp_path, tmp_path / "o")
    with pytest.raises(ValueError, match="Reserved"):
        run_hls_tiles_parallel(["N40W100"], "2022.01", "2022.02", tmp_path, tmp_path / "o", device="cpu")

    raw_dir, shp_path, _csv_path = _build_synthetic_hls_raw(tmp_path)
    csv2 = tmp_path / "deg_join2.csv"
    csv2.write_text("utm_tile,deg_tile\n14TML,N40W100\n14TNL,N40W100\n14TML,N41W100\n14TNL,N41W100\n", encoding="utf-8")
    try:
        import pystac  # noqa: F401
        can_stac = True
    except ImportError:
        can_stac = False

    par_hls = run_hls_tiles_parallel(
        ["N40W100", "N41W100"],
        start="2021.52",
        end="2022.05",
        indir=raw_dir,
        outdir=tmp_path / "par_hls",
        devices=devs,
        max_workers=2,
        io_workers=2,
        tile_join_csv=csv2,
        ref_shp=shp_path,
        resolution=0.001,
        bands=["Blue", "Green", "Red", "Nnir", "Swir1", "Swir2"],
        vi_list=["NDVI"],
        metrics_bands=["Red", "NDVI"],
        write_stac=can_stac,
        cache_dir=tmp_path / "lut_cache_par",
    )
    assert len(par_hls.results) == 2
    for res in par_hls.results:
        assert res.metric_cogs["Red"].is_file()
        if can_stac:
            assert res.stac_catalog is not None and res.stac_catalog.is_file()


def test_rf_crop_ml_runner_and_cli_regressions(tmp_path: Path):
    import importlib.util

    from rasterio.transform import from_origin
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from awards.compute.rf_infer import is_sklearn_forest
    from awards.io.cog_writer import write_cog
    from awards.pipelines.crop_ml import load_feature_cube_from_metric_cogs

    devices = _available_devices()
    rng = np.random.default_rng(77)
    X_tr = rng.normal(size=(300, 8)).astype(np.float32)
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0.0).astype(np.int64)
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=0).fit(X_tr, y_tr)
    X_te = rng.normal(size=(2000, 8)).astype(np.float32)
    ref_p = rf.predict_proba(X_te)[:, 1]

    # P1 #3: exact tree_batch_size invariance & 0 class/prob_u8 flips vs sklearn
    for tb in (13, 64, 200):
        p_cy, se_cy = predict_rf_proba_with_se(rf, X_te, tree_batch_size=tb, device="cpu", return_numpy=True)
        assert np.max(np.abs(p_cy - ref_p)) < 1e-14
        ff = FlatForest.from_sklearn(rf, device="cpu")
        p_ff, se_ff = predict_rf_proba_with_se(ff, X_te, tree_batch_size=tb, device="cpu", return_numpy=True)
        assert np.max(np.abs(p_ff - ref_p)) < 1e-14
        assert np.max(np.abs(se_ff - se_cy)) < 1e-14
        assert np.array_equal(p_ff >= 0.5, ref_p >= 0.5)
        assert np.array_equal(np.rint(p_ff * 100.0), np.rint(ref_p * 100.0))

    # P0 #1: FlatForest.to(dev).to("cpu") round-trip must never crash or corrupt weights
    for dev in devices:
        ff_d = FlatForest.from_sklearn(rf, device=dev)
        ff_back = ff_d.to("cpu")
        assert ff_back.threshold.dtype == torch.float64 and torch.isfinite(ff_back.threshold).all()
        assert ff_back.leaf_prob.dtype == torch.float64 and torch.isfinite(ff_back.leaf_prob).all()
        p_back, _ = predict_rf_proba_with_se(ff_back, X_te[:100], device="cpu", return_numpy=True)
        assert np.max(np.abs(p_back - ref_p[:100])) < (1e-5 if dev == "mps" else 1e-14)

    # P1 #5: uint16 cube & bool rejection
    cube_u16 = rng.integers(0, 5000, size=(8, 8, 8), dtype=np.uint16)
    for dev in devices:
        pr, pb, se = predict_rf_raster(rf, cube_u16, feature_nodata=0, device=dev)
        assert pr.shape == (8, 8) and pr.dtype == torch.uint8
    with pytest.raises(TypeError, match="numeric"):
        predict_rf_raster(rf, np.zeros((8, 4, 4), dtype=bool), device="cpu")

    # P1 #16: float64 MPS & integer clamping in aggregate_crop_probabilities / prob_to_class_with_mask
    for dev in devices:
        cm, wp, ws = aggregate_crop_probabilities(
            np.array([[[80.0, np.nan]], [[20.0, np.nan]]], dtype=np.float64),
            np.array([[[5.0, np.nan]], [[2.0, np.nan]]], dtype=np.float64),
            [1, 2], device=dev,
        )
        assert cm.cpu().tolist() == [[1, 255]] and wp.cpu().tolist() == [[80, 255]]
        _, wp2, ws2 = aggregate_crop_probabilities(
            np.array([[[-5, 300]], [[10, 50]]], dtype=np.int32),
            np.array([[[1, -2]], [[1, 300]]], dtype=np.int32),
            [1, 2], device=dev,
        )
        assert wp2.cpu().tolist() == [[10, 255]] and ws2.cpu().tolist() == [[1, 0]]
        cls_out = prob_to_class_with_mask(
            np.array([[40.0, 60.0]], dtype=np.float64), np.array([[1, 1]], dtype=np.uint8), [1], [50], device=dev,
        )
        assert cls_out.cpu().tolist() == [[0, 1]]

    # P1 #20: CalibratedClassifierCV(method="temperature") rejected cleanly if sklearn supports it
    try:
        cal_temp = CalibratedClassifierCV(rf, method="temperature", cv=2).fit(X_tr, y_tr)
        assert is_sklearn_forest(cal_temp) is False
        with pytest.raises(TypeError):
            FlatForest.from_sklearn(cal_temp)
    except ValueError:
        pass

    # P2: missing_go_to_left exact parity on NaN features
    X_nan = X_tr.copy()
    X_nan[rng.random(X_nan.shape) < 0.15] = np.nan
    rf_nan = RandomForestClassifier(n_estimators=20, max_depth=6, random_state=1).fit(X_nan, y_tr)
    X_te_nan = X_te[:200].copy()
    X_te_nan[rng.random(X_te_nan.shape) < 0.2] = np.nan
    ref_nan = rf_nan.predict_proba(X_te_nan)[:, 1]
    for dev in devices:
        ff_nan = FlatForest.from_sklearn(rf_nan, device=dev)
        p_nan, _ = predict_rf_proba_with_se(ff_nan, X_te_nan, nodata_value=None, device=dev, return_numpy=True)
        assert float(np.max(np.abs(p_nan - ref_nan))) < (1e-5 if dev == "mps" else 1e-14)

    # crop_ml: feature_nodata inheritance, mixed nodata error, dup band desc, float32 NaN aggregate, 50.7 thr, 0-byte regen
    tf = from_origin(500000.0, 4500000.0, 30.0, 30.0)
    f_arr = np.full((2, 8, 8), -9999, dtype=np.int16)
    f_arr[:, :4, :4] = 2000
    c1 = write_cog(tmp_path / "b1.tif", f_arr, transform=tf, crs="EPSG:32614", nodata=-9999, band_names=("p50", "smax"), blocksize=64)
    c2 = write_cog(tmp_path / "b2.tif", f_arr, transform=tf, crs="EPSG:32614", nodata=-32768, band_names=("p50", "smax"), blocksize=64)
    cdup = write_cog(tmp_path / "dup.tif", f_arr, transform=tf, crs="EPSG:32614", nodata=-9999, band_names=("p50", "p50"), blocksize=64)
    with pytest.raises(ValueError, match="Duplicate band description"):
        load_feature_cube_from_metric_cogs({"B": cdup})

    rf2 = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        rng.normal(2000, 500, size=(80, 2)).astype(np.float32), rng.integers(0, 2, size=80),
    )
    pr = predict_crop_tile(rf2, {"B1": c1}, tmp_path / "pred_nd", model_name="m", write_stac=False, device="cpu")
    with rasterio.open(pr.cog_path) as ds:
        arr = ds.read(1)
        assert (arr[4:, :] == 255).all() and (arr[:4, :4] != 255).all()
    pr.cog_path.write_bytes(b"")
    predict_crop_tile(rf2, {"B1": c1}, tmp_path / "pred_nd", model_name="m", write_stac=False, device="cpu", overwrite=False)
    assert pr.cog_path.stat().st_size > 0
    with pytest.raises(ValueError, match="Mixed nodata"):
        predict_crop_tile(rf2, {"B1": c1, "B2": c2}, tmp_path / "pred_mix", feature_names=["B1.p50", "B2.p50"], write_stac=False, device="cpu")

    p_f32 = np.array([[[80.0, np.nan], [30.0, np.nan]], [[5.0, np.nan], [2.0, np.nan]]], dtype=np.float32)
    pf = write_cog(tmp_path / "pf.tif", p_f32, transform=tf, crs="EPSG:32614", nodata=np.nan, band_names=("prob", "prob_se"), blocksize=64)
    agg = aggregate_crop_maps({1: pf}, tmp_path / "agg_f32", write_stac=False, device=devices[-1])
    with rasterio.open(agg.cog_path) as ds:
        a = ds.read()
        assert int(a[0, 0, 1]) == 255 and int(a[1, 0, 1]) == 255 and int(a[2, 0, 1]) == 255
        assert int(a[0, 0, 0]) == 1 and int(a[1, 0, 0]) == 80
    with pytest.raises(ValueError, match="whole integer"):
        aggregate_crop_maps({1: pf}, tmp_path / "agg_bad", class_thresholds={1: 50.7}, write_stac=False, device="cpu")

    # runner: unpicklable worker not masked by AssertionError + bad deg_tile rejected upfront
    with pytest.raises(Exception) as exc_info:
        run_tiles_parallel([1, 2], lambda x, d: x, devices="cpu", max_workers=2)
    assert not isinstance(exc_info.value, AssertionError)
    for bad_tile in ("", "../escape", "S00E000"):
        with pytest.raises(ValueError):
            run_hls_tiles_parallel([bad_tile], "2024.01", "2024.01", tmp_path, tmp_path / "o")

    # CLI: --feature_nodata parsing & duplicate integer key rejection
    spec = importlib.util.spec_from_file_location("run_crop_ml", REPO_ROOT / "script" / "ml" / "run_crop_ml.py")
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    assert cli_mod.parse_nodata_arg("-9999") == -9999
    with pytest.raises(ValueError, match="Duplicate integer key"):
        cli_mod.parse_int_keyed_map(cli_mod.parse_kv_map(["01=a.tif", "1=b.tif"]), "class_preds")
