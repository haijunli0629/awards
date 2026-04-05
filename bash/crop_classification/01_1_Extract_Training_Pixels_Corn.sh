#!/bin/bash
# This script runs the Sentinel-2 data query for the specified UTM tiles and date range, and saves the results to a CSV file.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
clz="corn"

tile="N40W100"

data_dir="${cur_dir}/../../data"

rule="CF_10_Day"

indir_met="${data_dir}/s2/2022.nbar.med.comp.deg.fill.met/2022.13-2022.30/${tile}/${rule}"

year=2022

# percentage of positive and negative samples to generate
pos_pct=0.0008

neg_pct=0.0002

outdir="${data_dir}/crop_classification/train"

# configuration file of input features for generating random pixels
conf="../../config/${clz}.met_dem.13-30.ini"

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
