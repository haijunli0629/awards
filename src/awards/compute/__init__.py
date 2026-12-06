from __future__ import annotations

import importlib
from typing import Any

EXPORTS: dict[str, tuple[str, str]] = {
    # Device, compilation, and YAML config
    "resolve_device": ("awards.compute.device", "resolve_device"),
    "float_dtype_for_device": ("awards.compute.device", "float_dtype_for_device"),
    "as_device_tensor": ("awards.compute.device", "as_device_tensor"),
    "normalize_invalid_values": ("awards.compute.device", "normalize_invalid_values"),
    "maybe_compile": ("awards.compute.device", "maybe_compile"),
    "default_cache_dir": ("awards.compute.device", "default_cache_dir"),
    "load_run_yaml": ("awards.compute.device", "load_run_yaml"),
    # HLS Fmask & masking
    "HLS_THERMAL_CANONICAL": ("awards.compute.hls_preprocess", "HLS_THERMAL_CANONICAL"),
    "HLS_L30_THERMAL_RAW": ("awards.compute.hls_preprocess", "HLS_L30_THERMAL_RAW"),
    "decode_hls_fmask": ("awards.compute.hls_preprocess", "decode_hls_fmask"),
    "is_hls_thermal_band": ("awards.compute.hls_preprocess", "is_hls_thermal_band"),
    "mask_hls_band": ("awards.compute.hls_preprocess", "mask_hls_band"),
    # Compositing & observation counts
    "CompositeResult": ("awards.compute.composite", "CompositeResult"),
    "medoid_composite": ("awards.compute.composite", "medoid_composite"),
    "count_observations": ("awards.compute.composite", "count_observations"),
    # Degree-tile overlap compositing
    "deg_tile_overlap_medoid": ("awards.compute.deg_tile", "deg_tile_overlap_medoid"),
    "deg_tile_overlap_obs": ("awards.compute.deg_tile", "deg_tile_overlap_obs"),
    # Cross-year linear gap filling
    "GapFillResult": ("awards.compute.gap_fill", "GapFillResult"),
    "shift_interval": ("awards.compute.gap_fill", "shift_interval"),
    "linear_gap_fill": ("awards.compute.gap_fill", "linear_gap_fill"),
    # Vegetation indices
    "ALL_VI_NAMES": ("awards.compute.vi", "ALL_VI_NAMES"),
    "DEFAULT_VI_NAMES": ("awards.compute.vi", "DEFAULT_VI_NAMES"),
    "VI_REQUIRED_ROLES": ("awards.compute.vi", "VI_REQUIRED_ROLES"),
    "canonical_vi_name": ("awards.compute.vi", "canonical_vi_name"),
    "resolve_band_roles": ("awards.compute.vi", "resolve_band_roles"),
    "compute_vi": ("awards.compute.vi", "compute_vi"),
    "compute_vis": ("awards.compute.vi", "compute_vis"),
    # Temporal metrics
    "SELF_METRIC_NAMES": ("awards.compute.metrics", "SELF_METRIC_NAMES"),
    "VI_RANKED_BASE_NAMES": ("awards.compute.metrics", "VI_RANKED_BASE_NAMES"),
    "INTERVAL_SPECS": ("awards.compute.metrics", "INTERVAL_SPECS"),
    "AMPLITUDE_SPECS": ("awards.compute.metrics", "AMPLITUDE_SPECS"),
    "ViRankIndex": ("awards.compute.metrics", "ViRankIndex"),
    "all_metric_names": ("awards.compute.metrics", "all_metric_names"),
    "compute_self_metrics": ("awards.compute.metrics", "compute_self_metrics"),
    "compute_all_metrics": ("awards.compute.metrics", "compute_all_metrics"),
    "compute_metrics_for_bands": ("awards.compute.metrics", "compute_metrics_for_bands"),
    # Random Forest inference & crop aggregation
    "FlatForest": ("awards.compute.rf_infer", "FlatForest"),
    "predict_rf_proba_with_se": ("awards.compute.rf_infer", "predict_rf_proba_with_se"),
    "predict_rf_raster": ("awards.compute.rf_infer", "predict_rf_raster"),
    "aggregate_crop_probabilities": ("awards.compute.rf_infer", "aggregate_crop_probabilities"),
    "prob_to_class_with_mask": ("awards.compute.rf_infer", "prob_to_class_with_mask"),
    # Sentinel-2 preprocessing, BRDF, and cloud masking
    "S2_ALL_SR_BANDS": ("awards.compute.s2_preprocess", "S2_ALL_SR_BANDS"),
    "S2AngleGrids5km": ("awards.compute.s2_preprocess", "S2AngleGrids5km"),
    "needs_n0400_offset": ("awards.compute.s2_preprocess", "needs_n0400_offset"),
    "harmonize_s2_dn": ("awards.compute.s2_preprocess", "harmonize_s2_dn"),
    "resample_s2_band": ("awards.compute.s2_preprocess", "resample_s2_band"),
    "parse_s2_angles_xml": ("awards.compute.s2_preprocess", "parse_s2_angles_xml"),
    "fill_angle_grid_5km": ("awards.compute.s2_preprocess", "fill_angle_grid_5km"),
    "interpolate_s2_angle_grid": ("awards.compute.s2_preprocess", "interpolate_s2_angle_grid"),
    "build_s2_mean_view_angles_5km": ("awards.compute.s2_preprocess", "build_s2_mean_view_angles_5km"),
    "S2_BRDF_PARAMS": ("awards.compute.s2_brdf", "S2_BRDF_PARAMS"),
    "ross_thick_kernel": ("awards.compute.s2_brdf", "ross_thick_kernel"),
    "li_sparse_r_kernel": ("awards.compute.s2_brdf", "li_sparse_r_kernel"),
    "brdf_c_factor": ("awards.compute.s2_brdf", "brdf_c_factor"),
    "apply_s2_brdf_from_5km": ("awards.compute.s2_brdf", "apply_s2_brdf_from_5km"),
    "DEFAULT_SCL_CLOUD_LABELS": ("awards.compute.s2_cloud", "DEFAULT_SCL_CLOUD_LABELS"),
    "FMASK_CLOUD_IDS": ("awards.compute.s2_cloud", "FMASK_CLOUD_IDS"),
    "build_cloud_masker": ("awards.compute.s2_cloud", "build_cloud_masker"),
    "scl_to_cloud_mask": ("awards.compute.s2_cloud", "scl_to_cloud_mask"),
    "fmask_cat_to_cloud_mask": ("awards.compute.s2_cloud", "fmask_cat_to_cloud_mask"),
    "additional_cloud_mask": ("awards.compute.s2_cloud", "additional_cloud_mask"),
    "union_cloud_masks": ("awards.compute.s2_cloud", "union_cloud_masks"),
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
