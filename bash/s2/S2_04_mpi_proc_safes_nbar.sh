#!/bin/bash
# This script processes Sentinel-2 data for the specified UTM tile using MPI parallel processing.
# Specifically, it applies NBAR correction to the Sentinel-2 data, which is computationally intensive and can benefit from parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
utm_tile="14TNL"  # "14TMK" "14TML" "14TNK" "14TNL"

data_dir="${cur_dir}/../../data/s2"

# directory to store downloaded Sentinel-2 data
s2_dir="${data_dir}/2022" 

tile_indir=${s2_dir}/${utm_tile}

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

# NBAR correction is computationally intensive, we use MPI processing for each SAFE folder in sequence.
# adjust the number of processes (NP) based on your CPU cores and memory size
NP=4

mpirun -np ${NP} python ${script_dir}/04_mpi_proc_safes_nbar.py --indir ${tile_indir} \
    --batch_size_in_height ${batch_size_in_height} \
    --batch_size_in_width ${batch_size_in_width}
