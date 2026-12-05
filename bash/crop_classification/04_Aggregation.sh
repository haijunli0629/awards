#!/bin/bash
# aggregate the binary results from RF-Corn and RF-Soy into a multi-class final map
# using MPI processing

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

tile="N40W100"

data_dir="${cur_dir}/../../data"

outdir="${data_dir}/crop_classification/predict"

mkdir -p $outdir

conf="${outdir}/${tile}.agg.yml"

# generate yml config file for aggregation
cat <<EOF > "$conf"
tile: ${tile}
binary_class:
  - idx: 1
    name: corn
    prob_file: ${outdir}/${tile}.corn.prob.tif
    prob_se_file: ${outdir}/${tile}.corn.prob_se.tif
  - idx: 2
    name: soy
    prob_file: ${outdir}/${tile}.soy.prob.tif
    prob_se_file: ${outdir}/${tile}.soy.prob_se.tif
aggregate_class:
  mask_file: ${outdir}/${tile}.agg.mask.tif
  prob_file: ${outdir}/${tile}.agg.prob.tif
  prob_se_file: ${outdir}/${tile}.agg.prob_se.tif
EOF

batch_size_in_height=2000

batch_size_in_width=2000

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/crop_classification"

NP=4

mpirun -np $NP python ${script_dir}/04_mpi_aggregate.py \
  -c $conf \
  -s $batch_size_in_height \
  -sw $batch_size_in_width

# Step 4.2: threshold aggregated probabilities into final crop classification map
python -m awards.ml.rf.prob_to_class_with_mask \
  -i "${outdir}/${tile}.agg.prob.tif" \
  -m "${outdir}/${tile}.agg.mask.tif" \
  -class_ids 1 2 \
  -prob_thresholds 50 50 \
  -o "${outdir}/${tile}.agg.pred.tif"
