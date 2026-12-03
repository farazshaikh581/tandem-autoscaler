#!/usr/bin/env bash
# One core's share of a sensitivity condition split by baseline and seed:
#   run_sens_lane.sh <core> <family:condition:baseline:seed>...   (seed "all" = seeds 0-6)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MALLOC_TRIM_THRESHOLD_=1073741824 MALLOC_TOP_PAD_=268435456 MALLOC_MMAP_THRESHOLD_=1073741824
core=$1; shift
for t in "$@"; do
  IFS=: read -r fam cond algo seed <<< "$t"
  s=(); [ "$seed" != all ] && s=(--seeds "$seed")
  taskset -c "$core" nice -n 5 "${PYTHON:-python3}" -u calibration/assumption_sensitivity.py --family "$fam" \
      --condition "$cond" --only "$algo" "${s[@]}" --part "$algo$seed" >> "logs/sens_lane_c$core.log" 2>&1
done
