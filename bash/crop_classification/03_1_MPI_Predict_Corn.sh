#!/bin/bash
# This script runs the Sentinel-2 data query for the specified UTM tiles and date range, and saves the results to a CSV file.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration

clz="corn"

conf="../../config/${clz}.met_dem.13-30.ini"

model_name="rfc.${clz}"

tile="N40W100"

data_dir="${cur_dir}/../../data"

rule="CF_10_Day"

indir_met="${data_dir}/s2/2022.nbar.med.comp.deg.fill.met/2022.13-2022.30/${tile}/${rule}"

in_model="${data_dir}/crop_classification/train/rfc.${clz}.model"

batch_size_in_height=2000

batch_size_in_width=2000

tgt_class_code=1

outdir="${data_dir}/crop_classification/predict"
mkdir -p $outdir

out_tif="${outdir}/${tile}.${clz}.pred.tif"

prob_out_tif="${outdir}/${tile}.${clz}.prob.tif"

prob_se_out_tif="${outdir}/${tile}.${clz}.prob_se.tif"

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/crop_classification"

NP=25

mpirun -np $NP python ${script_dir}/03_mpi_predict.py \
  -t $tile \
  -indir_met $indir_met \
  -im $in_model \
  -c $conf \
  -ot $out_tif \
  -s $batch_size_in_height \
  -sw $batch_size_in_width \
  --with-prob -ot_prob $prob_out_tif \
  --with-prob-se -ot_prob_se $prob_se_out_tif --tgt_class_code $tgt_class_code \
  --n_jobs 1
