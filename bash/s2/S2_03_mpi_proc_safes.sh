#!/bin/bash
# This script processes Sentinel-2 data for the specified UTM tile using MPI parallel processing.
# Specifically, it
#   convert *.jp2 surface reflectanceto GeoTIFF format,
#   generate cloud masks,
#   resample 20-m bands to 10-m resolution

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
utm_tile="14TNL"  # "14TMK" "14TML" "14TNK" "14TNL"

data_dir="${cur_dir}/../../data/s2"

# directory to store downloaded Sentinel-2 data
s2_dir="${data_dir}/2022" 

tile_indir=${s2_dir}/${utm_tile}

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

# number of processes for parallel processing, it has to be greater the number of SAFE folders in the tile directory
# adjust the number of processes (NP) based on your CPU cores and memory size
NP=4  

mpirun -np ${NP} python ${script_dir}/03_mpi_proc_safes.py --indir ${tile_indir} 
