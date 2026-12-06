from __future__ import annotations

import importlib
from typing import Any

EXPORTS: dict[str, tuple[str, str]] = {
    # HLS
    "DEFAULT_HLS_BANDS": ("awards.pipelines.hls", "DEFAULT_HLS_BANDS"),
    "HlsPipelineResult": ("awards.pipelines.hls", "HlsPipelineResult"),
    "run_hls_pipeline": ("awards.pipelines.hls", "run_hls_pipeline"),
    "run_hls_from_yaml": ("awards.pipelines.hls", "run_hls_from_yaml"),
    # Sentinel-2
    "DEFAULT_S2_BANDS": ("awards.pipelines.s2", "DEFAULT_S2_BANDS"),
    "S2PipelineResult": ("awards.pipelines.s2", "S2PipelineResult"),
    "run_s2_pipeline": ("awards.pipelines.s2", "run_s2_pipeline"),
    "run_s2_from_yaml": ("awards.pipelines.s2", "run_s2_from_yaml"),
    # Crop ML
    "CropRfTrainResult": ("awards.pipelines.crop_ml", "CropRfTrainResult"),
    "CropPredictResult": ("awards.pipelines.crop_ml", "CropPredictResult"),
    "CropAggregateResult": ("awards.pipelines.crop_ml", "CropAggregateResult"),
    "load_feature_cube_from_metric_cogs": ("awards.pipelines.crop_ml", "load_feature_cube_from_metric_cogs"),
    "sample_training_pixels": ("awards.pipelines.crop_ml", "sample_training_pixels"),
    "train_crop_rf": ("awards.pipelines.crop_ml", "train_crop_rf"),
    "predict_crop_tile": ("awards.pipelines.crop_ml", "predict_crop_tile"),
    "aggregate_crop_maps": ("awards.pipelines.crop_ml", "aggregate_crop_maps"),
    # Multi-GPU / multi-tile parallel runner
    "ParallelRunResult": ("awards.pipelines.runner", "ParallelRunResult"),
    "available_devices": ("awards.pipelines.runner", "available_devices"),
    "run_tiles_parallel": ("awards.pipelines.runner", "run_tiles_parallel"),
    "run_hls_tiles_parallel": ("awards.pipelines.runner", "run_hls_tiles_parallel"),
}

__all__ = list(EXPORTS)


def __getattr__(name: str) -> Any:
    spec = EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
