#!/usr/bin/env bash
set -euo pipefail

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"
repo_dir="${cur_dir}/../.."

# Example: run the fused PyTorch HLS ARD pipeline for one degree tile.
python "${repo_dir}/script/hls/run_hls_ard.py" \
    --indir "${repo_dir}/data/hls" \
    --outdir "${repo_dir}/data/hls_ard" \
    --deg_tile "N40W100" \
    --ref_shp "${repo_dir}/config/shp/N40W100.shp" \
    --tile_join_csv "${repo_dir}/config/deg_join_s2_N40W100.csv" \
    --frequency "1w" \
    --start "2025.30" \
    --end "2025.30" \
    --device "auto"
