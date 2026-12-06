#!/usr/bin/env python

from __future__ import annotations

import argparse
import logging
import math
import sys
from datetime import datetime
from typing import Any

from awards.compute.device import load_run_yaml
from awards.pipelines.crop_ml import (
    aggregate_crop_maps,
    predict_crop_tile,
    sample_training_pixels,
    train_crop_rf,
)

logger = logging.getLogger(__name__)


def setup_cli_logging() -> None:
    try:
        from awards.common import yml_logging

        yml_logging.setup_logging()
    except ImportError:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def parse_nodata_arg(raw: str) -> int | float:
    val = float(raw)
    if math.isfinite(val) and val.is_integer() and "." not in raw and "e" not in raw.lower():
        return int(raw)
    return val


def parse_int_keyed_map(raw_map: dict[Any, Any], label: str) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for k, v in raw_map.items():
        ik = int(k)
        if ik in out:
            raise ValueError(f"Duplicate integer key {ik} in {label} arguments")
        out[ik] = v
    return out


def parse_kv_map(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in items:
        if "=" not in entry:
            raise ValueError(f"Expected KEY=VALUE entry, got {entry!r}")
        k, v = entry.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key or not val:
            raise ValueError(f"Empty key or value in {entry!r}")
        if key in out:
            raise ValueError(f"Duplicate key {key!r} in KEY=VALUE arguments")
        out[key] = val
    return out


def resolve_feature_names(args_features: list[str] | None, params: dict[str, Any]) -> list[str] | None:
    if args_features is not None:
        return args_features
    has_features = params.get("features") is not None
    has_feature_names = params.get("feature_names") is not None
    if has_features and has_feature_names and list(params["features"]) != list(params["feature_names"]):
        raise ValueError("Conflicting 'features' and 'feature_names' entries in YAML config.")
    if has_feature_names:
        return list(params["feature_names"])
    if has_features:
        return list(params["features"])
    return None


def pick(cli_val: Any, params: dict[str, Any], key: str, default: Any = None) -> Any:
    if cli_val is not None:
        return cli_val
    if params.get(key) is not None:
        return params[key]
    return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AWARDS COG-native Crop ML runner")
    parser.add_argument("--config", help="Optional flat YAML file with run parameters")
    parser.add_argument("--mode", choices=("train", "predict", "aggregate"), default=None)
    parser.add_argument("--metric_cogs", nargs="+", help="BAND=PATH pairs to metric ZSTD COGs")
    parser.add_argument("--label_raster", help="Reference uint8 label raster (for --mode train)")
    parser.add_argument("--model", help="Path to joblib model file (for --mode predict)")
    parser.add_argument("--model_name", default=None, help="Model/output name prefix")
    parser.add_argument("--features", nargs="+", help="Ordered feature list (e.g. NBAR_B08.p50 NDVI.smax)")
    parser.add_argument("--feature_nodata", type=parse_nodata_arg, default=None, help="Explicit feature NoData value")
    parser.add_argument("--class_preds", nargs="+", help="CLASS_ID=PRED_COG pairs (for --mode aggregate)")
    parser.add_argument("--class_thresholds", nargs="+", help="CLASS_ID=THRESHOLD_PCT pairs (for --mode aggregate)")
    parser.add_argument("--n_estimators", type=int, default=None)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, cuda:0, mps")
    parser.add_argument("--compile_mode", default=None)
    parser.add_argument("-o", "--outdir", default=None, help="Output directory")
    parser.add_argument("--validate_cog", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_cli_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    params: dict[str, Any] = load_run_yaml(args.config) if args.config else {}

    mode = pick(args.mode, params, "mode", "predict")
    if mode not in ("train", "predict", "aggregate"):
        parser.error(f"Unsupported mode {mode!r}; expected one of 'train', 'predict', 'aggregate'.")

    outdir = pick(args.outdir, params, "outdir")
    if not outdir:
        parser.error("--outdir (or outdir in --config) is required.")

    begin = datetime.now()
    if mode == "train":
        cogs = parse_kv_map(args.metric_cogs) if args.metric_cogs is not None else params.get("metric_cogs")
        if not cogs:
            parser.error("--metric_cogs (or metric_cogs in --config) is required for --mode train.")
        lbl = pick(args.label_raster, params, "label_raster")
        if not lbl:
            parser.error("--label_raster (or label_raster in --config) is required for --mode train.")
        feats = resolve_feature_names(args.features, params)

        sample_kwargs: dict[str, Any] = {"feature_names": feats}
        for key in ("valid_labels", "max_samples_per_class", "random_state"):
            if params.get(key) is not None:
                sample_kwargs[key] = params[key]
        feat_nd = pick(args.feature_nodata, params, "feature_nodata")
        if feat_nd is not None:
            sample_kwargs["feature_nodata"] = feat_nd
        X, y, feat_names = sample_training_pixels(cogs, lbl, **sample_kwargs)

        model_name = pick(args.model_name, params, "model_name", "crop_rf")
        train_kwargs: dict[str, Any] = {
            "feature_names": feat_names,
            "n_estimators": int(pick(args.n_estimators, params, "n_estimators", 200)),
            "calibrate": bool(pick(args.calibrate, params, "calibrate", False)),
            "outdir": outdir,
            "model_name": model_name,
        }
        for key in (
            "max_depth",
            "min_samples_leaf",
            "min_samples_split",
            "max_features",
            "class_weight",
            "calibration_method",
            "calibration_cv",
            "test_size",
            "random_state",
            "n_jobs",
        ):
            if params.get(key) is not None:
                train_kwargs[key] = params[key]
        res = train_crop_rf(X, y, **train_kwargs)
        logger.info(
            "Trained %s -> %s (test_acc=%.3f, test_f1=%.3f)",
            model_name,
            res.model_path,
            res.test_accuracy,
            res.test_f1,
        )
    elif mode == "predict":
        cogs = parse_kv_map(args.metric_cogs) if args.metric_cogs is not None else params.get("metric_cogs")
        if not cogs:
            parser.error("--metric_cogs (or metric_cogs in --config) is required for --mode predict.")
        model_p = pick(args.model, params, "model")
        if not model_p:
            parser.error("--model (or model in --config) is required for --mode predict.")

        pred_kwargs: dict[str, Any] = {
            "model_name": pick(args.model_name, params, "model_name", "crop_rf"),
            "feature_names": resolve_feature_names(args.features, params),
            "device": pick(args.device, params, "device", "auto"),
            "compile_mode": pick(args.compile_mode, params, "compile_mode", None),
            "validate_cog": bool(pick(args.validate_cog, params, "validate_cog", False)),
            "overwrite": bool(pick(args.overwrite, params, "overwrite", True)),
        }
        for key in (
            "tgt_class_code",
            "prob_threshold",
            "with_se",
            "pixel_batch_size",
            "tree_batch_size",
            "write_stac",
            "compress",
            "zstd_level",
            "blocksize",
        ):
            if params.get(key) is not None:
                pred_kwargs[key] = params[key]
        feat_nd = pick(args.feature_nodata, params, "feature_nodata")
        if feat_nd is not None:
            pred_kwargs["feature_nodata"] = feat_nd
        res = predict_crop_tile(model_p, cogs, outdir, **pred_kwargs)
        logger.info("Predicted %s -> %s in %.2fs", res.model_name, res.cog_path, res.elapsed_sec)
    else:
        raw_preds = parse_kv_map(args.class_preds) if args.class_preds is not None else params.get("class_preds")
        if not raw_preds:
            parser.error("--class_preds (or class_preds in --config) is required for --mode aggregate.")
        preds_int = parse_int_keyed_map(raw_preds, "class_preds")
        thr_raw = (
            parse_kv_map(args.class_thresholds)
            if args.class_thresholds is not None
            else params.get("class_thresholds")
        )
        thr_int: dict[int, Any] | None = None
        if thr_raw:
            thr_int = {
                k: (float(v) if isinstance(v, float) or ("." in str(v)) else int(v))
                for k, v in parse_int_keyed_map(thr_raw, "class_thresholds").items()
            }

        agg_kwargs: dict[str, Any] = {
            "class_thresholds": thr_int,
            "device": pick(args.device, params, "device", "auto"),
            "validate_cog": bool(pick(args.validate_cog, params, "validate_cog", False)),
            "overwrite": bool(pick(args.overwrite, params, "overwrite", True)),
        }
        for key in ("other_class_id", "out_name", "write_stac", "compress", "zstd_level", "blocksize"):
            if params.get(key) is not None:
                agg_kwargs[key] = params[key]
        res = aggregate_crop_maps(preds_int, outdir, **agg_kwargs)
        logger.info("Aggregated crop map -> %s in %.2fs", res.cog_path, res.elapsed_sec)

    logger.info("Done in %s", datetime.now() - begin)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logger.exception(exc)
        sys.exit(1)
