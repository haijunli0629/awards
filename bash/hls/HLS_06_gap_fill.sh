#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
deg_tile="N40W100"  

data_dir="${cur_dir}/../../data/hls.out"

base_indir="${data_dir}/C30.med.deg" 

base_outdir="${data_dir}/C30.med.deg.fill" 

frequency="1w"

with_individual_meta=True

# for demonstration, we only process the 4 most commonly used bands, you can easily modify the code to process more bands if needed
bands=("Blue" "Red" "Green" "Nnir") 

# "2025.20" - "2025.28" is the 20th - 28th weekly period in 2025
# Except for the starting (20th) and ending (28th) intervals, all intervals between 20th and 28th weekly period in 2025 will be gap-filled
start_year_nth="2025.20"
end_year_nth="2025.28"

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

python ${script_dir}/06_gap_fill.py \
    -i $base_indir -o $base_outdir \
    -t $deg_tile --frequency $frequency \
    --start_year_nth $start_year_nth --end_year_nth $end_year_nth \
    -s $batch_size_in_height -sw $batch_size_in_width \
    --with-individual-meta -b "${bands[@]}" 
