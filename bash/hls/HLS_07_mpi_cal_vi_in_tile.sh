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

indir="${deg_fill_dir}/${year}"

outdir="${deg_fill_dir}/${year}"

 # the 28th weekly period
nth_of_frequencies=($(echo {30..30}))

# supported VIs: ["NBR", "NDTI", "NDVI", "NDWI", "NDBI", "NDSI", "EVI", "SAVI", "REP", "IRECI", "NIRv", "SWSW"]
# you will need Red, Nnir, Swir1 bands processed in the previous steps to calculate these VIs
# so make sure to include these bands in the previous steps if you want to calculate these VIs
vi_list=("NDVI" "NDWI")

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

NP=1

mpirun -np ${NP} python ${script_dir}/07_mpi_cal_vi_in_tile.py \
    -i $indir -o $outdir \
    -t $deg_tile -f $freq -y $year \
    --nth_of_frequencies "${nth_of_frequencies[@]}" \
    --vi_list "${vi_list[@]}" 
