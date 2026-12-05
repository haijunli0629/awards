#!/bin/bash
# This script runs the Sentinel-2 data query for the specified UTM tiles and date range, and saves the results to a CSV file.

cur_dir="$( cd -- "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"

# configuration
# utm_tiles=("14TMK" "14TML" "14TNK" "14TNL")
utm_tiles=("14TNL")

start_date="2022-07-10"
end_date="2022-07-19"

# Level-2A (surface reflectance)
level=2  

# maximum cloud cover percentage
cloud_cover=80  

outcsv="${cur_dir}/../../data/s2/query_results.csv"
mkdir -p "$(dirname "$outcsv")"

# -------------------------------- run script --------------------------------
script_dir="${cur_dir}/../../script/s2"

python ${script_dir}/01_query.py --tiles_list ${utm_tiles[@]} \
    --start_date ${start_date} --end_date ${end_date} \
    --level ${level} --cloud_cover ${cloud_cover} \
    --outcsv ${outcsv}
