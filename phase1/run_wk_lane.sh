#!/usr/bin/env bash
# Churn-weight check: retrain TANDEM and QR-DQN with w_k (--w-churn) changed from its
# default 0.5, the one reward weight the Pareto sweep does not vary.
# Usage: run_wk_lane.sh <core> <label> <algo:seed:family:wk>...
# Tag: azure_wk<wk>[_seed<s>] or bb_wk<wk>[_seed<s>]; results in eval/eval_<algo>_all_<tag>.csv.
set -u
cd "$(dirname "$0")"
mkdir -p logs models eval
export OMP_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=1073741824 MALLOC_TOP_PAD_=268435456 MALLOC_MMAP_THRESHOLD_=1073741824
PY="${PYTHON:-python3}"
core="$1"; label="$2"; shift 2
for job in "$@"; do
  IFS=: read -r a s fam wk <<< "$job"
  if [ "$fam" = azure ]; then tag="azure_wk${wk}"; fa=""; else tag="bb_wk${wk}"; fa="--trace-family bitbrains"; fi
  [ "$s" != 0 ] && tag="${tag}_seed${s}"
  name="${a}_all_${tag}"
  if [ -f "models/${name}.zip" ] && [ -f "eval/eval_${name}.csv" ]; then echo "SKIP $name"; continue; fi
  echo "[$(date -u +%F' '%T)] [lane $label] START $name"
  taskset -c "$core" nice -n 19 "$PY" train.py --algo "$a" --seed "$s" --tag "$tag" --w-churn "$wk" \
      $fa --timesteps 300000 --no-tb > "logs/train_${name}.log" 2>&1
  echo "[$(date -u +%F' '%T)] [lane $label] DONE  $name rc=$?"
done
touch "eval/.wk_${label}_done"
