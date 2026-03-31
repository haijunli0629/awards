#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
deg_tile="N40W100"  # "14TMK" "14TML" "14TNK" "14TNL"

# composite freq and res
freq=10d  # 10 days
res=10m
rule=$freq.$res

# res in degree for geographic projection
geo_res=0.0001 # 10m

data_dir="${cur_dir}/../../data/s2"

deg_dir="${data_dir}/2022.nbar.med.comp.deg" 

deg_fill_dir="${data_dir}/2022.nbar.med.comp.deg.fill" 

year=2022

# the 18 10-day period
nth_of_frequencies=($(echo {18..18}))

# bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B05" "NBAR_B06" "NBAR_B07" "NBAR_B08" "NBAR_B11" "NBAR_B12" "NBAR_B8A")

# for visual check, we only composite 4 bands (B02: Blue, B03: Green, B04: Red, B08: NIR) to speed up the processing and reduce the storage requirement; 
# users can use all 10 bands for their applications if needed.
bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B08")

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

indir="${deg_dir}/${deg_tile}/${freq}.${res}"
outdir="${deg_fill_dir}/${deg_tile}/${freq}.${res}"

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

NP=4

mpirun -np ${NP} python ${script_dir}/10_mpi_linear_gap_fill.py \
    -i $indir -r $res -f $freq -y $year -o $outdir \
    -s $batch_size_in_height -sw $batch_size_in_width \
    --nth_of_frequencies "${nth_of_frequencies[@]}" \
    --with-nbar --with-individual-meta -b "${bands[@]}" 
