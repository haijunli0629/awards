#!/bin/bash
# This script generate per-pixel statistics of valid (cloud-free) observations for the median composite from time-series Sentinel-2 data 
#   for the specified UTM tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
tile="14TNL"  # "14TMK" "14TML" "14TNK" "14TNL"

# composite freq and res
freq=10d  # 10 days
res=10m

data_dir="${cur_dir}/../../data/s2"

# directory to store downloaded Sentinel-2 data
s2_dir="${data_dir}/2022" 

comp_valid_obs_dir="${data_dir}/2022.valid.obs.med.comp" 

year=2022

 # "2022-07-10" - "2022-07-19" is the 20th 10-day period
nth_of_frequencies=($(echo {20..20}))

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

indir=$s2_dir/$tile
outdir=$comp_valid_obs_dir/$tile/$freq.$res

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

NP=4

mpirun -np ${NP} python ${script_dir}/07_2_mpi_valid_obs_composite.py \
    -i $indir -r $res -f $freq -o $outdir \
    -s $batch_size_in_height \
    -sw $batch_size_in_width \
    --nth_of_frequencies "${nth_of_frequencies[@]}" 