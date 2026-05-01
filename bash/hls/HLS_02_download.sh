#!/bin/bash
# This script runs the data download for the specified UTM tiles and date range, and saves the results to a output directory.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# tiles and date range configuration
# utm_tiles=("14TMK" "14TML" "14TNK" "14TNL")

utm_tiles=("14TNL")

start_date="2025-07-23"

end_date="2025-07-29"

hls_dir="${cur_dir}/../../data/hls"

product="both" # options: "S30", "L30", "both"

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/hls"

python ${script_dir}/02_download.py --tiles_list ${utm_tiles[@]} \
    --start_date ${start_date} --end_date ${end_date} \
    --outdir ${hls_dir} --product ${product}
