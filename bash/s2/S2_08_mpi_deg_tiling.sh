#!/bin/bash
# This script convert UTM tiles to degree tiles, and generate per-pixel statistics of all observations for the median composite from time-series Sentinel-2 data 
#   for the specified degree tile using MPI parallel processing.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# to demonstrate, we only process one tile here, but you can easily modify the code to process other tiles
tile="N40W100"  # "14TMK" "14TML" "14TNK" "14TNL"

# composite freq and res
freq=10d  # 10 days
res=10m
rule=$freq.$res

# res in degree for geographic projection
geo_res=0.0001 # 10m

data_dir="${cur_dir}/../../data/s2"

comp_dir="${data_dir}/2022.nbar.med.comp" 

deg_dir="${data_dir}/2022.nbar.med.comp.deg" 

 # "2022-07-10" - "2022-07-19" is the 20th 10-day period
nth_of_frequencies=($(echo {20..20}))

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

# 1-degree tile shapefiles for spatial join
deg_shp_dir="${cur_dir}/../../data/shp/global_1_deg"

# csv file showing the spatiao join relationship between Sentinel-2 tiles and degree tiles
deg_s2_csv="${cur_dir}/../../data/deg_join_s2_N40W100.csv"

# for demonstration, we only composite 4 bands (B02: Blue, B03: Green, B04: Red, B08: NIR) to speed up the processing and reduce the storage requirement; 
# users can use all 10 bands for their applications if needed.
bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B08")

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

NP=4

mpirun -np ${NP} python ${script_dir}/08_mpi_deg_tiling.py \
    -csv $deg_s2_csv -ishps $deg_shp_dir \
    -i $comp_dir -o $deg_dir \
    -t $tile --rule $rule \
    -s $batch_size_in_height -sw $batch_size_in_width \
    -r $geo_res \
    -b "${bands[@]}" \
    --with-nbar 
