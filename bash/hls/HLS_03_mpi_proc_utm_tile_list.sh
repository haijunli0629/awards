#!/bin/bash
# This script processes data for the specified UTM tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles

# utm_tile="14TNL"  # "14TMK" "14TML" "14TNK" "14TNL"
utm_list="${cur_dir}/tiles.csv" # without the column name and index
mapfile -t tiles < <(tr -d '\r' < "$utm_list")

indir="${cur_dir}/../../data/hls"

outdir="${cur_dir}/../../data/hls.out"

year=2025

month=6

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

# number of processes for parallel processing, it has to be greater the number of SAFE folders in the tile directory
# adjust the number of processes (NP) based on your CPU cores and memory size
NP=4  

max_tiles=2  # Set to 0 to process all tiles

if (( max_tiles > 0 )); then
    tiles=("${tiles[@]:0:max_tiles}")
fi

for tile in "${tiles[@]}"; do
    utm_tile="$tile"
    mpirun -np ${NP} python ${script_dir}/03_mpi_proc_utm_tile.py \
        --base_indir ${indir} --base_outdir ${outdir} \
        -y ${year} -t ${utm_tile} -m ${month}
done
