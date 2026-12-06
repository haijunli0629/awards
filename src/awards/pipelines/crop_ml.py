from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import rasterio
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from awards.common import const
from awards.compute.device import as_device_tensor, resolve_device
from awards.compute.rf_infer import (
    aggregate_crop_probabilities,
    predict_rf_raster,
    prob_to_class_with_mask,
)
from awards.io.cog_writer import write_cog
from awards.io.reader import (
    RasterGrid,
    grid_from_dataset,
    grids_spatially_match,
    inspect_raster,
    nodata_values_match,
    read_raster_window,
)


@dataclass(frozen=True)
class CropRfTrainResult:
    """Outputs and evaluation metrics from ``train_crop_rf``."""

    model: Any
    feature_names: tuple[str, ...]
    train_accuracy: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    oob_score: float | None
    n_train: int
    n_test: int
    feature_importances: dict[str, float]
    model_path: Path | None = None
    metrics_path: Path | None = None


@dataclass(frozen=True)
class CropPredictResult:
    """Outputs and timings from ``predict_crop_tile``."""

    model_name: str
    cog_path: Path
    stac_catalog: Path | None
    device: str
    grid: RasterGrid
    feature_names: tuple[str, ...]
    elapsed_sec: float


@dataclass(frozen=True)
class CropAggregateResult:
    """Outputs from ``aggregate_crop_maps``."""

    cog_path: Path
    stac_catalog: Path | None
    class_ids: tuple[int, ...]
    band_names: tuple[str, ...]
    grid: RasterGrid
    elapsed_sec: float


def load_feature_cube_from_metric_cogs(
    metric_cogs: Mapping[str, str | Path],
    feature_names: Sequence[str] | None = None,
) -> tuple[torch.Tensor, tuple[str, ...], RasterGrid]:
    """Read requested ``<band>.<metric>`` features from aligned multi-band metric COGs."""
    if not metric_cogs:
        raise ValueError("metric_cogs mapping must not be empty.")
    if feature_names is not None and len(feature_names) == 0:
        raise ValueError("feature_names must not be empty when provided.")

    band_to_src: dict[str, str | Path] = dict(metric_cogs)
    cog_descs: dict[str, dict[str, int]] = {}
    cog_dtypes: dict[str, np.dtype] = {}
    ref_grid: RasterGrid | None = None

    for bname, src in band_to_src.items():
        grid = inspect_raster(src)
        if ref_grid is None:
            ref_grid = grid
        elif not grids_spatially_match(ref_grid, grid):
            raise ValueError(
                f"Metric COG {src} spatial grid (shape={grid.shape}, crs={grid.epsg or grid.crs_wkt[:40]!r}, "
                f"transform={grid.transform}) does not match reference "
                f"(shape={ref_grid.shape}, crs={ref_grid.epsg or ref_grid.crs_wkt[:40]!r}, transform={ref_grid.transform})"
            )
        descs_map: dict[str, int] = {}
        for idx, desc in enumerate(grid.band_names):
            if desc in descs_map:
                raise ValueError(f"Duplicate band description {desc!r} in metric COG {src}")
            descs_map[desc] = idx + 1
        cog_descs[bname] = descs_map
        cog_dtypes[bname] = np.dtype(grid.dtype)

    if ref_grid is None:
        raise ValueError("metric_cogs mapping must not be empty.")

    if feature_names is None:
        resolved_specs: list[tuple[str, str, int]] = []
        for bname in band_to_src:
            for mname, b_idx in cog_descs[bname].items():
                resolved_specs.append((f"{bname}.{mname}", bname, b_idx))
    else:
        band_keys_desc = sorted(cog_descs, key=len, reverse=True)
        resolved_specs = []
        for fname in feature_names:
            matched_band: str | None = None
            mname = ""
            for bname in band_keys_desc:
                prefix = f"{bname}."
                if fname.startswith(prefix):
                    matched_band = bname
                    mname = fname[len(prefix) :]
                    break
            if matched_band is None:
                if "." not in fname:
                    raise ValueError(f"Feature name {fname!r} must have format '<band>.<metric>'")
                bname_guess = fname.split(".", 1)[0]
                raise KeyError(f"Band {bname_guess!r} (from feature {fname!r}) not in metric_cogs {sorted(cog_descs)}")
            if mname not in cog_descs[matched_band]:
                raise KeyError(
                    f"Metric {mname!r} not found in {matched_band} COG (available: {list(cog_descs[matched_band])[:8]}...)"
                )
            resolved_specs.append((fname, matched_band, cog_descs[matched_band][mname]))

    by_cog: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for out_i, (_fname, bname, b_idx) in enumerate(resolved_specs):
        by_cog[bname].append((out_i, b_idx))

    common_dtype = np.result_type(*(cog_dtypes[bname] for bname in by_cog))
    h, w = ref_grid.shape
    cube = np.empty((len(resolved_specs), h, w), dtype=common_dtype)
    for bname, pairs in by_cog.items():
        b_indices = [bi for _, bi in pairs]
        arr, _ = read_raster_window(band_to_src[bname], bands=b_indices, out_dtype=common_dtype)
        for local_i, (out_i, _) in enumerate(pairs):
            cube[out_i] = arr[local_i]

    out_names = tuple(spec[0] for spec in resolved_specs)
    return torch.from_numpy(cube), out_names, ref_grid


def sample_training_pixels(
    metric_cogs: Mapping[str, str | Path],
    label_raster: str | Path | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    valid_labels: Sequence[int] = (0, 1),
    max_samples_per_class: int | None = None,
    feature_nodata: int | float = const.Int16_NoData,
    random_state: int = const.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Sample ``(X, y)`` training pixels directly from multi-band metric COGs and a label raster."""
    if max_samples_per_class is not None and int(max_samples_per_class) <= 0:
        raise ValueError(f"max_samples_per_class must be > 0, got {max_samples_per_class}")
    unique_labels = tuple(dict.fromkeys(int(v) for v in valid_labels))
    if not unique_labels:
        raise ValueError("valid_labels must not be empty.")

    cube_t, resolved_names, ref_grid = load_feature_cube_from_metric_cogs(metric_cogs, feature_names)
    if isinstance(label_raster, np.ndarray):
        lbl = label_raster
        if lbl.shape != ref_grid.shape:
            raise ValueError(f"label_raster shape {lbl.shape} != metric COG shape {ref_grid.shape}")
    else:
        lbl, lbl_grid = read_raster_window(label_raster, bands=1)
        if not grids_spatially_match(ref_grid, lbl_grid):
            raise ValueError(
                f"label_raster {label_raster} spatial grid (shape={lbl_grid.shape}, "
                f"crs={lbl_grid.epsg or lbl_grid.crs_wkt[:40]!r}, transform={lbl_grid.transform}) "
                f"does not match metric COGs (shape={ref_grid.shape}, "
                f"crs={ref_grid.epsg or ref_grid.crs_wkt[:40]!r}, transform={ref_grid.transform})"
            )

    n_feat, h, w = cube_t.shape
    x_all = cube_t.numpy().reshape(n_feat, h * w).T
    y_all = lbl.reshape(h * w)

    nodata_is_nan = isinstance(feature_nodata, (float, np.floating)) and math.isnan(float(feature_nodata))
    if np.issubdtype(x_all.dtype, np.floating):
        if nodata_is_nan:
            valid_feat = ~np.all(~np.isfinite(x_all), axis=1)
        else:
            valid_feat = ~np.all((~np.isfinite(x_all)) | (x_all == float(feature_nodata)), axis=1)
    elif nodata_is_nan:
        valid_feat = np.ones((x_all.shape[0],), dtype=bool)
    else:
        valid_feat = ~np.all(x_all == int(feature_nodata), axis=1)
    rng = np.random.default_rng(random_state)

    chosen_idx: list[np.ndarray] = []
    for cls_val in unique_labels:
        idx_c = np.flatnonzero(valid_feat & (y_all == cls_val))
        if idx_c.size == 0:
            continue
        if max_samples_per_class is not None and idx_c.size > int(max_samples_per_class):
            idx_c = rng.choice(idx_c, size=int(max_samples_per_class), replace=False)
        chosen_idx.append(idx_c)

    if not chosen_idx:
        raise ValueError(f"No valid training pixels found for labels {unique_labels}.")

    all_idx = np.concatenate(chosen_idx)
    rng.shuffle(all_idx)
    return x_all[all_idx].astype(np.float32), y_all[all_idx].astype(np.uint8), resolved_names


def train_crop_rf(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    min_samples_split: int = 2,
    max_features: str | int | float = "sqrt",
    class_weight: str | Mapping[int, float] | None = "balanced",
    calibrate: bool = False,
    calibration_method: str = "sigmoid",
    calibration_cv: int = 3,
    test_size: float = 0.2,
    random_state: int = const.RANDOM_STATE,
    n_jobs: int = -1,
    outdir: str | Path | None = None,
    model_name: str = "crop_rf",
) -> CropRfTrainResult:
    """Train a Random Forest (optionally calibrated) crop classifier and evaluate on a holdout split."""
    x_arr = np.asarray(X, dtype=np.float32)
    y_raw = np.asarray(y)
    feat_tuple = tuple(feature_names)
    if not feat_tuple:
        raise ValueError("feature_names must not be empty.")
    if x_arr.ndim != 2 or x_arr.shape[1] != len(feat_tuple):
        raise ValueError(f"X shape {x_arr.shape} does not match {len(feat_tuple)} feature_names.")
    if y_raw.ndim != 1 or len(y_raw) != len(x_arr):
        raise ValueError(f"y shape {y_raw.shape} must be 1D with length {len(x_arr)}.")
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if np.issubdtype(y_raw.dtype, np.floating):
        if not np.all(np.isfinite(y_raw)) or not np.all(np.floor(y_raw) == y_raw):
            raise ValueError("y must contain finite integer class codes in [0, 255].")
    if y_raw.size == 0 or int(np.min(y_raw)) < 0 or int(np.max(y_raw)) > 255:
        raise ValueError("y class codes must be non-empty integers in [0, 255].")
    y_arr = y_raw.astype(np.uint8)

    unique_cls, cls_counts = np.unique(y_arr, return_counts=True)
    n_classes = int(unique_cls.size)
    if n_classes < 2:
        raise ValueError(f"Training requires at least 2 distinct classes, found {unique_cls.tolist()}.")

    x_arr = np.where(np.isfinite(x_arr), x_arr, float(const.Int16_NoData))
    n_samples = len(y_arr)
    n_test_est = int(np.ceil(float(test_size) * n_samples))
    n_train_est = n_samples - n_test_est
    can_stratify = int(cls_counts.min()) >= 2 and n_test_est >= n_classes and n_train_est >= n_classes
    stratify = y_arr if can_stratify else None

    x_tr, x_te, y_tr, y_te = train_test_split(
        x_arr, y_arr, test_size=float(test_size), random_state=int(random_state), stratify=stratify
    )

    base_rf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        min_samples_split=int(min_samples_split),
        max_features=max_features,
        class_weight=class_weight,
        oob_score=not calibrate,
        random_state=int(random_state),
        n_jobs=int(n_jobs),
    )

    if calibrate:
        tr_counts = np.unique(y_tr, return_counts=True)[1]
        if int(calibration_cv) > int(tr_counts.min()):
            raise ValueError(
                f"calibration_cv={calibration_cv} exceeds minimum training class count ({int(tr_counts.min())})."
            )
        model: Any = CalibratedClassifierCV(base_rf, method=calibration_method, cv=int(calibration_cv))
        model.fit(x_tr, y_tr)
        oob: float | None = None
        imp_arr = np.mean([c.estimator.feature_importances_ for c in model.calibrated_classifiers_], axis=0)
    else:
        model = base_rf.fit(x_tr, y_tr)
        raw_oob = getattr(model, "oob_score_", None)
        oob = float(raw_oob) if (raw_oob is not None and np.isfinite(raw_oob)) else None
        imp_arr = model.feature_importances_

    y_tr_pred = model.predict(x_tr)
    y_te_pred = model.predict(x_te)
    train_acc = float(accuracy_score(y_tr, y_tr_pred))
    test_acc = float(accuracy_score(y_te, y_te_pred))
    if n_classes == 2:
        pos_label = int(unique_cls[1])
        test_prec = float(precision_score(y_te, y_te_pred, pos_label=pos_label, zero_division=0))
        test_rec = float(recall_score(y_te, y_te_pred, pos_label=pos_label, zero_division=0))
        test_f1 = float(f1_score(y_te, y_te_pred, pos_label=pos_label, zero_division=0))
    else:
        test_prec = float(precision_score(y_te, y_te_pred, average="weighted", zero_division=0))
        test_rec = float(recall_score(y_te, y_te_pred, average="weighted", zero_division=0))
        test_f1 = float(f1_score(y_te, y_te_pred, average="weighted", zero_division=0))
    importances = {name: float(val) for name, val in zip(feat_tuple, imp_arr)}

    model_path: Path | None = None
    metrics_path: Path | None = None
    if outdir is not None:
        out_p = Path(outdir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        model_path = out_p / f"{model_name}.model"
        metrics_path = out_p / f"{model_name}.metrics.json"
        joblib.dump({"model": model, "feature_names": feat_tuple}, model_path)
        metrics_path.write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "calibrated": calibrate,
                    "n_train": int(len(y_tr)),
                    "n_test": int(len(y_te)),
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "test_precision": test_prec,
                    "test_recall": test_rec,
                    "test_f1": test_f1,
                    "oob_score": oob,
                    "feature_names": list(feat_tuple),
                    "feature_importances": importances,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return CropRfTrainResult(
        model=model,
        feature_names=feat_tuple,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        test_precision=test_prec,
        test_recall=test_rec,
        test_f1=test_f1,
        oob_score=oob,
        n_train=int(len(y_tr)),
        n_test=int(len(y_te)),
        feature_importances=importances,
        model_path=model_path,
        metrics_path=metrics_path,
    )


def predict_crop_tile(
    model: Any | str | Path,
    metric_cogs: Mapping[str, str | Path],
    outdir: str | Path,
    *,
    model_name: str = "crop",
    feature_names: Sequence[str] | None = None,
    tgt_class_code: int = 1,
    prob_threshold: float = 0.5,
    with_se: bool = True,
    feature_nodata: int | float | None = None,
    device: str | torch.device = "auto",
    compile_mode: str | None = None,
    pixel_batch_size: int = 131072,
    tree_batch_size: int = 64,
    write_stac: bool = True,
    compress: str = "ZSTD",
    zstd_level: int = 3,
    blocksize: int = 512,
    validate_cog: bool = False,
    overwrite: bool = True,
) -> CropPredictResult:
    """Predict ``(pred, prob, prob_se)`` multi-band ZSTD COG using Welford Random Forest inference."""
    t0 = time.perf_counter()
    loaded_feats = feature_names
    payload = joblib.load(model) if isinstance(model, (str, Path)) else model
    if isinstance(payload, dict) and "model" in payload:
        est = payload["model"]
        if loaded_feats is None:
            loaded_feats = payload.get("feature_names")
    else:
        est = payload

    out_root = Path(outdir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cog_path = out_root / f"{model_name}.pred.tif"
    dev = resolve_device(device)

    if not overwrite and cog_path.is_file() and cog_path.stat().st_size > 0:
        ref_grid = inspect_raster(cog_path)
        resolved_names = tuple(loaded_feats) if loaded_feats is not None else ()
    else:
        cube_t, resolved_names, ref_grid = load_feature_cube_from_metric_cogs(metric_cogs, loaded_feats)
        resolved_nodata: int | float
        if feature_nodata is not None:
            resolved_nodata = feature_nodata
        else:
            first_nd = ref_grid.nodata
            for src in metric_cogs.values():
                g = inspect_raster(src)
                if not nodata_values_match(first_nd, g.nodata):
                    raise ValueError(
                        f"Mixed nodata values across metric_cogs ({first_nd!r} vs {g.nodata!r} in {src}); "
                        "pass explicit feature_nodata to override."
                    )
            resolved_nodata = const.Int16_NoData if first_nd is None else first_nd
        pred_u8, prob_u8, se_u8 = predict_rf_raster(
            est,
            cube_t,
            tgt_class_code=tgt_class_code,
            prob_threshold=prob_threshold,
            with_se=with_se,
            feature_nodata=resolved_nodata,
            out_nodata=const.UInt8_NoData,
            pixel_batch_size=pixel_batch_size,
            tree_batch_size=tree_batch_size,
            device=dev,
            compile_mode=compile_mode,
        )
        stack_u8 = torch.stack([pred_u8, prob_u8, se_u8], dim=0).cpu()
        write_cog(
            cog_path,
            stack_u8,
            transform=ref_grid.transform,
            crs=ref_grid.crs_wkt,
            nodata=const.UInt8_NoData,
            band_names=("pred", "prob", "prob_se"),
            compress=compress,
            zstd_level=zstd_level,
            blocksize=blocksize,
            discrete=True,
            validate_cog=validate_cog,
            overwrite=overwrite,
        )

    stac_path: Path | None = None
    if write_stac:
        from awards.io.stac_export import build_stac_item, write_stac_catalog

        now = datetime.now(timezone.utc)
        stac_root = out_root / "stac"
        item_id = f"crop_pred-{model_name}"
        item = build_stac_item(
            item_id,
            {"prediction": cog_path},
            start_datetime=now,
            end_datetime=now,
            properties={"awards:product": "crop_prediction", "awards:model": model_name},
        )
        stac_path = write_stac_catalog(
            stac_root,
            [item],
            catalog_id="awards-crop-ml",
            collection_id="awards-crop-ml",
            merge_existing=True,
        )

    return CropPredictResult(
        model_name=model_name,
        cog_path=cog_path,
        stac_catalog=stac_path,
        device=str(dev),
        grid=ref_grid,
        feature_names=resolved_names,
        elapsed_sec=time.perf_counter() - t0,
    )


def aggregate_crop_maps(
    class_predictions: Mapping[int, CropPredictResult | str | Path],
    outdir: str | Path,
    *,
    class_thresholds: Mapping[int, int] | None = None,
    other_class_id: int = 0,
    out_name: str = "crop_map",
    device: str | torch.device = "auto",
    write_stac: bool = True,
    compress: str = "ZSTD",
    zstd_level: int = 3,
    blocksize: int = 512,
    validate_cog: bool = False,
    overwrite: bool = True,
) -> CropAggregateResult:
    """Aggregate per-class prediction COGs into a single multi-class crop map ZSTD COG."""
    t0 = time.perf_counter()
    if not class_predictions:
        raise ValueError("class_predictions must not be empty.")

    thr_ids: list[int] = []
    thr_vals: list[int] = []
    if class_thresholds:
        for raw_cid, raw_thr in class_thresholds.items():
            if isinstance(raw_thr, bool):
                raise ValueError(
                    f"class_thresholds[{raw_cid}] must be an integer percentage in [0, 100], got {raw_thr!r}"
                )
            if isinstance(raw_thr, (float, np.floating)):
                thr_f = float(raw_thr)
                if 0.0 < thr_f < 1.0:
                    raise ValueError(
                        f"class_thresholds[{raw_cid}]={raw_thr} looks like a [0, 1] fraction; "
                        "pass integer percentages in [0, 100] (e.g. 50 for 50%)."
                    )
                if not math.isfinite(thr_f) or not thr_f.is_integer():
                    raise ValueError(
                        f"class_thresholds[{raw_cid}]={raw_thr} must be a whole integer percentage in [0, 100]."
                    )
            thr_i = int(raw_thr)
            if not (0 <= thr_i <= 100):
                raise ValueError(f"class_thresholds[{raw_cid}] must be in [0, 100], got {raw_thr}")
            thr_ids.append(int(raw_cid))
            thr_vals.append(thr_i)

    class_ids = tuple(int(c) for c in class_predictions)
    out_root = Path(outdir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cog_path = out_root / f"{out_name}.tif"

    if not overwrite and cog_path.is_file() and cog_path.stat().st_size > 0:
        ref_grid = inspect_raster(cog_path)
        names = list(ref_grid.band_names)
    else:
        prob_list: list[np.ndarray] = []
        se_list: list[np.ndarray] = []
        ref_grid = None

        for entry in class_predictions.values():
            cog_src: str | Path = entry.cog_path if isinstance(entry, CropPredictResult) else entry
            with rasterio.open(cog_src) as ds:
                descs = list(ds.descriptions)
                p_band = (descs.index("prob") + 1) if "prob" in descs else 2
                se_band = (descs.index("prob_se") + 1) if "prob_se" in descs else 3
                arr = ds.read([p_band, se_band])
                grid = grid_from_dataset(ds, band_indices=[p_band, se_band])
            if ref_grid is None:
                ref_grid = grid
            elif not grids_spatially_match(ref_grid, grid):
                raise ValueError(
                    f"Prediction COG {cog_src} spatial grid (shape={grid.shape}, "
                    f"crs={grid.epsg or grid.crs_wkt[:40]!r}, transform={grid.transform}) "
                    f"does not match reference (shape={ref_grid.shape}, "
                    f"crs={ref_grid.epsg or ref_grid.crs_wkt[:40]!r}, transform={ref_grid.transform})"
                )
            prob_list.append(arr[0])
            se_list.append(arr[1])

        if ref_grid is None:
            raise ValueError("class_predictions must not be empty.")
        dev = resolve_device(device)
        probs_t = as_device_tensor(np.stack(prob_list, axis=0), device=dev)
        ses_t = as_device_tensor(np.stack(se_list, axis=0), device=dev)

        cls_t, win_p_t, win_se_t = aggregate_crop_probabilities(probs_t, ses_t, class_ids, device=dev)
        layers = [cls_t, win_p_t, win_se_t]
        names = ["class_id", "prob", "prob_se"]

        if thr_ids:
            masked_cls = prob_to_class_with_mask(
                win_p_t, cls_t, thr_ids, thr_vals, other_class_id=other_class_id, device=dev
            )
            layers.append(masked_cls)
            names.append("class_masked")

        write_cog(
            cog_path,
            torch.stack(layers, dim=0).cpu(),
            transform=ref_grid.transform,
            crs=ref_grid.crs_wkt,
            nodata=const.UInt8_NoData,
            band_names=names,
            compress=compress,
            zstd_level=zstd_level,
            blocksize=blocksize,
            discrete=True,
            validate_cog=validate_cog,
            overwrite=overwrite,
        )

    stac_path: Path | None = None
    if write_stac:
        from awards.io.stac_export import build_stac_item, write_stac_catalog

        now = datetime.now(timezone.utc)
        stac_root = out_root / "stac"
        item_id = f"crop_agg-{out_name}"
        item = build_stac_item(
            item_id,
            {"crop_map": cog_path},
            start_datetime=now,
            end_datetime=now,
            properties={"awards:product": "crop_map", "awards:class_ids": list(class_ids)},
        )
        stac_path = write_stac_catalog(
            stac_root,
            [item],
            catalog_id="awards-crop-ml",
            collection_id="awards-crop-ml",
            merge_existing=True,
        )

    return CropAggregateResult(
        cog_path=cog_path,
        stac_catalog=stac_path,
        class_ids=class_ids,
        band_names=tuple(names),
        grid=ref_grid,
        elapsed_sec=time.perf_counter() - t0,
    )
