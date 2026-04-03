#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# the 1-degree tile to process
deg_tile="N40W100"

data_dir="${cur_dir}/../../data/hls.out"

# directory to store gapfilled degree tile results
deg_fill_dir="${data_dir}/C30.med.deg.fill"

# directory to store metrics degree tile results
deg_met_dir="${data_dir}/C30.med.deg.fill.met"

freq="1w"

year=2025

# May. ~ Oct.
start_year_nth="$year.14"
end_year_nth="$year.43"

vi="NDVI"

# for demonstration, we are only using the the following bands, user can specify more bands as needed
band_list=("Red" "Nnir" "Swir1" "Swir2" "NDVI" "NDWI")

frequency="1w"

batch_size_in_height=2000
batch_size_in_width=2000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

python ${script_dir}/08_metrics_all.py \
    -i $deg_fill_dir -o $deg_met_dir -t $deg_tile \
    -vi $vi -f $frequency  -b ${band_list[@]} \
    -start_year_nth $start_year_nth -end_year_nth $end_year_nth \
    -s $batch_size_in_height -sw $batch_size_in_width
