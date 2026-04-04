#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
tile="N40W100" 

rule="CF_1_Week"  # weekly compositing frequency

# res in degree for geographic projection
geo_res=0.00025   # approximate pixel 30 m

year=2025

data_dir="${cur_dir}/../../data/hls.out"

base_indir="${data_dir}/C30.med/$year" 

base_outdir="${data_dir}/C30.med.deg/$year" 

 #the 30th 10-day period
nth_of_frequencies=($(echo {30..30}))

batch_size_in_height=2000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=2000

# 1-degree tile shapefiles for spatial join
deg_shp_dir="${cur_dir}/../../data/shp/global_1_deg"

# csv file showing the spatiao join relationship between Sentinel-2 tiles and degree tiles
deg_s2_csv="${cur_dir}/../../config/deg_join_s2_N40W100.csv"

# for demonstration, we only process the 4 most commonly used bands, you can easily modify the code to process more bands if needed
bands=("Blue" "Red" "Green" "Nnir") 

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

python ${script_dir}/05_deg_tiling.py \
    -csv $deg_s2_csv -ishps $deg_shp_dir \
    -i $base_indir -o $base_outdir \
    -y $year -t $tile --rule $rule \
    -s $batch_size_in_height -sw $batch_size_in_width \
    -r $geo_res \
    -b "${bands[@]}" \
    --nth_of_frequencies "${nth_of_frequencies[@]}" 
