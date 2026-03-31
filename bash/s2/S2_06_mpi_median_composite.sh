#!/bin/bash
# This script generate median composite from time-series Sentinel-2 data for the specified UTM tile using MPI parallel processing.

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

comp_dir="${data_dir}/2022.nbar.med.comp"

# bands to process
# bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B05" "NBAR_B06" "NBAR_B07" "NBAR_B08" "NBAR_B11" "NBAR_B12" "NBAR_B8A")
# for demonstration, we only process the 4 most commonly used bands, you can easily modify the code to process more bands if needed
bands=("NBAR_B02" "NBAR_B03" "NBAR_B04" "NBAR_B08")

year=2022

 # "2022-07-10" - "2022-07-19" is the 20th 10-day period
nth_of_frequencies=($(echo {20..20}))

batch_size_in_height=1000  # number of rows for each batch, you can adjust it based on your memory size and image size, smaller batch size will use less memory but take more time
batch_size_in_width=1000

indir=$s2_dir/$tile
outdir=$comp_dir/$tile/$freq.$res

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

NP=4

mpirun -np ${NP} python ${script_dir}/06_mpi_median_composite.py \
    -i $indir -r $res -f $freq -o $outdir \
    -s $batch_size_in_height \
    -sw $batch_size_in_width \
    --band_suffix "_Masked" --with-simple-out-band \
    --with-nbar -b "${bands[@]}" \
    --nth_of_frequencies "${nth_of_frequencies[@]}" 