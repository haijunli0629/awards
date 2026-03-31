#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
deg_tile="N40W100"  # "14TMK" "14TML" "14TNK" "14TNL"

data_dir="${cur_dir}/../../data/s2"

fill_dir="${data_dir}/2022.nbar.med.comp.deg.fill" 
met_dir="${data_dir}/2022.nbar.med.comp.deg.fill.met" 

year=2022

# May. ~ Oct.
start_year_nth="$year.13"
end_year_nth="$year.30"

vi="NBAR_NDVI"

# bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B05" "NBAR_B06" "NBAR_B07" "NBAR_B08" "NBAR_B8A" "NBAR_B11" "NBAR_B12" "NBAR_NDVI" "NBAR_SWSW")
# we only calculate metrics for NBAR_B08 and NBAR_NDVI for demonstration, you can easily modify the code to calculate metrics for other bands by changing the "bands" variable
bands=("NBAR_B08" "NBAR_NDVI")
frequency="10d"

batch_size_in_height=2000
batch_size_in_width=2000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

python ${script_dir}/12_metrics_all.py \
    -i $fill_dir -o $met_dir -t $deg_tile \
    -vi $vi -f $frequency  -b ${bands[@]} \
    -start_year_nth $start_year_nth -end_year_nth $end_year_nth \
    -s $batch_size_in_height -sw $batch_size_in_width --with-nbar
