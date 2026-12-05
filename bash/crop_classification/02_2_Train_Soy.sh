#!/bin/bash
# train random forest model for soybean (RF-Soy)

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration

tile="N40W100"

data_dir="${cur_dir}/../../data"

pos_pct=0.0008

neg_pct=0.0002

outdir="${data_dir}/crop_classification/train"

mkdir -p $outdir

clz="soy"

conf="${cur_dir}/../../config/${clz}.met_dem.13-30.ini"

in_csv="${outdir}/${tile}.p${pos_pct}.n${neg_pct}.${clz}.csv"

model_name="rfc.${clz}"

# mode parameters
max_depth=20
max_features="sqrt"
min_samples_leaf=5
min_samples_split=5
n_estimators=100

# number of processes to run the training job, -1 means using all CPUs;
# adjust the number if needed
n_jobs=-1

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/crop_classification"

python ${script_dir}/02_train.py \
  -i $in_csv \
  -c $conf \
  -n $model_name \
  -o $outdir \
  -max_depth $max_depth \
  -max_features $max_features \
  -min_samples_leaf $min_samples_leaf \
  -min_samples_split $min_samples_split \
  -n_estimators $n_estimators \
  -n_jobs $n_jobs
