#!/usr/bin/env bash
set -euo pipefail

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"
repo_dir="${cur_dir}/../.."

met_dir="${repo_dir}/data/s2_ard/metrics/N40W100"
ml_dir="${repo_dir}/data/ml"

# 1) Train a binary crop Random Forest model directly from multi-band metric COGs.
python "${repo_dir}/script/ml/run_crop_ml.py" \
    --mode train \
    --metric_cogs \
        NBAR_B08="${met_dir}/NBAR_B08.metrics.tif" \
        NBAR_B11="${met_dir}/NBAR_B11.metrics.tif" \
        NBAR_B12="${met_dir}/NBAR_B12.metrics.tif" \
        NDVI="${met_dir}/NDVI.metrics.tif" \
    --label_raster "${ml_dir}/labels_corn.tif" \
    --model_name "corn" \
    --n_estimators 200 \
    --outdir "${ml_dir}/models"

# 2) Predict probability, SE, and binary class map for a tile.
python "${repo_dir}/script/ml/run_crop_ml.py" \
    --mode predict \
    --model "${ml_dir}/models/corn.joblib" \
    --metric_cogs \
        NBAR_B08="${met_dir}/NBAR_B08.metrics.tif" \
        NBAR_B11="${met_dir}/NBAR_B11.metrics.tif" \
        NBAR_B12="${met_dir}/NBAR_B12.metrics.tif" \
        NDVI="${met_dir}/NDVI.metrics.tif" \
    --model_name "corn" \
    --device "auto" \
    --outdir "${ml_dir}/pred/N40W100"

# 3) Aggregate per-crop prediction COGs into a single multi-class crop map.
python "${repo_dir}/script/ml/run_crop_ml.py" \
    --mode aggregate \
    --class_preds \
        1="${ml_dir}/pred/N40W100/corn.pred.tif" \
        5="${ml_dir}/pred/N40W100/soy.pred.tif" \
    --class_thresholds 1=50 5=50 \
    --device "auto" \
    --outdir "${ml_dir}/agg/N40W100"
