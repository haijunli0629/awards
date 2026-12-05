#!/bin/bash
# extract random pixels from reference map (label) and input temporal metrics (features), 
# and saves the results to 
#   1. a csv file that could be used as training input directly
#   2. a geotiff file showing the sampled pixels

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
clz="corn"

tile="N40W100"

data_dir="${cur_dir}/../../data"

rule="CF_10_Day"

# input dir of metrics for training
indir_met="${data_dir}/s2/2022.nbar.med.comp.deg.fill.met/2022.13-2022.30/${tile}/${rule}"

year=2022

# percentage of positive and negative samples to generate
# we use a small fraction to for illustration; you can modify the numbers if needed
pos_pct=0.0008

neg_pct=0.0002

# output dir for sampled pixels
outdir="${data_dir}/crop_classification/train"
mkdir -p "$outdir"

# configuration file of input features for generating random pixels
conf="${cur_dir}/../../config/${clz}.met_dem.13-30.ini"

tgt_file="${data_dir}/crop_classification/reference/${tile}.10m.map.${clz}.tif"

# output csv file for sampled pixels
out_csv="${outdir}/${tile}.p${pos_pct}.n${neg_pct}.${clz}.csv"

# output tif file for sampled pixels
out_sample_tif="${outdir}/${tile}.p${pos_pct}.n${neg_pct}.${clz}.tif"


# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/crop_classification"

python ${script_dir}/01_extract_training_pixels.py \
  -indir_met $indir_met \
  -tile_id $tile -o $outdir -tgt $tgt_file -c ${conf} \
  -pos_pct $pos_pct -neg_pct $neg_pct \
  -y $year -tgt_clz $clz --tgt_code 1
