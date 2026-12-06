#!/usr/bin/env bash
set -euo pipefail

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"
repo_dir="${cur_dir}/../.."

# Example: run the fused PyTorch Sentinel-2 L2A ARD pipeline (N0400 + cloud mask + BRDF NBAR).
python "${repo_dir}/script/s2/run_s2_ard.py" \
    --indir "${repo_dir}/data/s2/2022" \
    --outdir "${repo_dir}/data/s2_ard" \
    --deg_tile "N40W100" \
    --ref_shp "${repo_dir}/config/shp/N40W100.shp" \
    --tile_join_csv "${repo_dir}/config/deg_join_s2_N40W100.csv" \
    --frequency "10d" \
    --start "2022.20" \
    --end "2022.20" \
    --cloud_backend "fmask_scl_union" \
    --apply_brdf \
    --device "auto"
