[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)
# AWARDS
## Automated Workflow for Analysis Ready Data from Satellite imagery

<img src="logo.png" alt="Logo" width="750">

Logo created using Google Gemini

## About
Automated Workflow for Analysis Ready Data from Satellite imagery (AWARDS) is a PyTorch-accelerated workflow for generating wall-to-wall satellite Analysis Ready Data (ARD) and crop classification maps directly as multi-band ZSTD Cloud Optimized GeoTIFFs (COGs) with STAC 1.0 catalogs.

Key capabilities:
- **Fused HLS ARD pipeline** (`awards.pipelines.run_hls_pipeline`): NASA HLS L30/S30 discovery, Fmask decoding & cloud/aerosol masking, QA-aware medoid compositing, bit-exact static warp LUT degree-tiling, cross-year linear gap-filling, 12 vegetation indices, and 54 spectral-temporal & VI-ranked phenological metrics.
- **Fused Sentinel-2 L2A ARD pipeline** (`awards.pipelines.run_s2_pipeline`): ESA Baseline `>= N0400` harmonization, pluggable cloud masking (`fmask_scl_union`, `scl_only`, `scl_add_union`, `fmask_only`, or custom callables), pure-PyTorch Lucht (2000) / Roy et al. (2017a,b) RTLSR BRDF NBAR correction, compositing, degree-tiling, gap-filling, VIs, and metrics.
- **COG-native Crop ML engine** (`awards.pipelines.crop_ml`): training pixel sampling from multi-band metric COGs, scikit-learn Random Forest training (with optional probability calibration), vectorized PyTorch/CPU Welford probability + standard-error inference, and multi-class probability aggregation with SE tie-breaking.
- **CPU, CUDA, and Apple Silicon MPS support** with multi-GPU tile parallelism (`awards.pipelines.run_hls_tiles_parallel`, `awards.pipelines.run_tiles_parallel`).

## License
This repository is licensed under the GNU General Public License v3.0. See [LICENSE](./LICENSE) for details.

## Supported Data Sources
- [Sentinel-2 data from Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/)
- [HLS data from NASA EarthData](https://www.earthdata.nasa.gov/)

## Installation

### 1. Create the Conda environment
```bash
conda env create -f env.yml --name awards_env
conda activate awards_env
```
For NVIDIA CUDA GPUs, install the matching CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. (Optional) Install Fmask for Sentinel-2 `fmask_scl_union` cloud masking
If you want to run Sentinel-2 cloud masking with `cloud_backend="fmask_scl_union"` or `"fmask_only"`, install `py-fmask-ext` and `py-fmask-l2a`:
```bash
pip install git+https://github.com/haijunli0629/py-fmask-ext.git
pip install git+https://github.com/haijunli0629/py-fmask-l2a.git
```
(Without these packages, `cloud_backend="scl_only"` and `"scl_add_union"` work out of the box.)

### 3. Install AWARDS
```bash
pip install -e ".[geo,dev]"
python -c "import awards; print(awards.__version__)"
```

### 4. Register Jupyter kernel (for tutorials)
```bash
python -m ipykernel install --user --name awards_env --display-name "awards_env"
```

## Quick Start (CLI & Python API)

### Query and download raw data
```bash
# HLS (NASA EarthData)
python script/hls/01_query.py --tiles_list 14TNL --start_date 2025-07-23 --end_date 2025-07-29 --outdir data/hls
python script/hls/02_download.py --tiles_list 14TNL --start_date 2025-07-23 --end_date 2025-07-29 --outdir data/hls

# Sentinel-2 L2A (Copernicus CDSE)
python script/s2/01_query.py --tiles_list 14TNL --start_date 2022-07-10 --end_date 2022-07-19 --level 2 --cloud_cover 80 --outcsv data/s2/query_results.csv
python script/s2/02_download.py --tiles_list 14TNL --start_date 2022-07-10 --end_date 2022-07-19 --level 2 --cloud_cover 80 --outdir data/s2/2022
```

### Run fused ARD pipelines
```bash
# HLS ARD (ZSTD COGs + STAC 1.0 catalog)
python script/hls/run_hls_ard.py \
    --indir data/hls --outdir data/hls_ard \
    --deg_tile N40W100 --ref_shp config/shp/N40W100.shp \
    --tile_join_csv config/deg_join_s2_N40W100.csv \
    --frequency 1w --start 2025.30 --end 2025.30 --device auto

# Sentinel-2 L2A ARD with BRDF NBAR + Fmask/SCL cloud masking
python script/s2/run_s2_ard.py \
    --indir data/s2/2022 --outdir data/s2_ard \
    --deg_tile N40W100 --ref_shp config/shp/N40W100.shp \
    --tile_join_csv config/deg_join_s2_N40W100.csv \
    --frequency 10d --start 2022.20 --end 2022.20 \
    --cloud_backend fmask_scl_union --apply_brdf --device auto
```

Both CLIs also accept `--config run.yaml` (flat key-value YAML matching `run_hls_pipeline` / `run_s2_pipeline` keyword arguments), with CLI flags overriding YAML values.

### Run Crop Classification ML
```bash
python script/ml/run_crop_ml.py --mode train --metric_cogs NBAR_B08=path/to/NBAR_B08.metrics.tif NDVI=path/to/NDVI.metrics.tif --label_raster labels.tif --model_name corn --outdir ml/models
python script/ml/run_crop_ml.py --mode predict --model ml/models/corn.joblib --metric_cogs NBAR_B08=path/to/NBAR_B08.metrics.tif NDVI=path/to/NDVI.metrics.tif --model_name corn --device auto --outdir ml/pred
python script/ml/run_crop_ml.py --mode aggregate --class_preds 1=ml/pred/corn.pred.tif 5=ml/pred/soy.pred.tif --class_thresholds 1=50 5=50 --device auto --outdir ml/agg
```

## Tutorials & Sample Data

Sample datasets on Zenodo:
- Sentinel-2 ARD and 10-m crop classification: [AWARDS Sentinel-2 ARD Sample Dataset V1](https://doi.org/10.5281/zenodo.19430754)
- HLS ARD: [AWARDS HLS ARD Sample Dataset V1](https://doi.org/10.5281/zenodo.19443402)

### Notebook Tutorials
- **HLS ARD** (`jupyter/hls/`):
  - `HLS_01_Query_Download.ipynb` — Query and download HLS L30/S30 granules from NASA EarthData.
  - `HLS_02_ARD_Pipeline.ipynb` — Run `run_hls_pipeline`, inspect multi-band ZSTD COGs and STAC outputs, and scale across tiles/GPUs.
- **Sentinel-2 ARD** (`jupyter/s2/`):
  - `S2_01_Query_Download.ipynb` — Query and download Sentinel-2 L2A `.SAFE` products from CDSE.
  - `S2_02_ARD_Pipeline.ipynb` — Run `run_s2_pipeline` (N0400 harmonization, cloud masking, RTLSR BRDF NBAR, compositing, gap-fill, VIs, metrics).
- **Crop Classification** (`jupyter/crop_classification/`):
  - `01_Train_Crop_RF.ipynb` — Sample training pixels from metric COGs and train/evaluate Random Forest models.
  - `02_Predict_and_Aggregate.ipynb` — Run Welford RF tile inference (probability + SE) and aggregate multi-class crop maps.
- **COG & STAC Export** (`jupyter/GeoTIFF_COG_STAC_Export.ipynb`):
  - Pack GeoTIFF bands into multi-band ZSTD COGs and build/validate a STAC 1.0 static catalog via `awards.io`.

### Scripts & Shell Wrappers
- **Python CLIs**: `script/hls/`, `script/s2/`, `script/ml/`
- **Shell examples**: `bash/hls/`, `bash/s2/`, `bash/ml/`

## Running Tests
```bash
pytest tests/ -v
```
