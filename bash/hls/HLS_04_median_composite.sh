#!/bin/bash
# This script generate median composite from time-series Sentinel-2 data for the specified UTM tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
tile="14TNL"  # "14TMK" "14TML" "14TNK" "14TNL"

# composite freq and res
freq="1w"  # weekly

base_indir="${cur_dir}/../../data/hls.out"
base_outdir="${base_indir}/C30.med"

mkdir -p $base_outdir

# bands to process
# for demonstration, we only process the 4 most commonly used bands, you can easily modify the code to process more bands if needed
bands=("Blue" "Red" "Green" "Nnir") 

year=2025

 # the 30th weekly period
nth_of_frequencies=($(echo {30..30}))

batch_size_in_height=2000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=2000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

python ${script_dir}/04_median_composite.py \
    -i $base_indir -o $base_outdir \
    -y $year -t $tile \
    -f $freq \
    -s $batch_size_in_height \
    -sw $batch_size_in_width \
    -b "${bands[@]}" \
    --nth_of_frequencies "${nth_of_frequencies[@]}" 