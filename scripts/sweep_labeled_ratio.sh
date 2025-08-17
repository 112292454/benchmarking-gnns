#!/usr/bin/env bash
set -euo pipefail

# A simple sweep launcher for varying labeled ratios and seeds in parallel.
# Usage example:
#   bash scripts/sweep_labeled_ratio.sh \
#     --config /home/gzy/py/benchmarking-gnns/configs/ZINC.json \
#     --dataset ZINC --model GatedGCN --gpu_id 0 \
#     --out_dir /home/gzy/py/benchmarking-gnns/out/ \
#     --ratios "0.05 0.1 0.2 0.5 1.0" \
#     --seeds  "0 1 2" \
#     --max_jobs 3
# Optional: --label_indices_path /abs/path/to/precomputed_indices.json

CONFIG=""
DATASET="ZINC"
MODEL="GatedGCN"
GPU_ID="0"
OUT_DIR="/home/gzy/py/benchmarking-gnns/out/"
RATIOS=("0.1" "0.2" "0.5" "1.0")
SEEDS=("0")
MAX_JOBS=2
LABEL_IDX_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2;;
    --dataset) DATASET="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --gpu_id) GPU_ID="$2"; shift 2;;
    --out_dir) OUT_DIR="$2"; shift 2;;
    --ratios) IFS=' ' read -r -a RATIOS <<< "$2"; shift 2;;
    --seeds) IFS=' ' read -r -a SEEDS <<< "$2"; shift 2;;
    --max_jobs) MAX_JOBS="$2"; shift 2;;
    --label_indices_path) LABEL_IDX_PATH="$2"; shift 2;;
    -h|--help)
      sed -n '1,80p' "$0"; exit 0;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "$CONFIG" ]]; then
  echo "Missing --config"; exit 1
fi

# Ensure output dir exists
mkdir -p "$OUT_DIR"

cd /home/gzy/py/benchmarking-gnns

launch_job() {
  local ratio="$1"; local seed="$2"
  local cmd="python main_molecules_graph_regression.py --config $CONFIG --dataset $DATASET --model $MODEL --gpu_id $GPU_ID --out_dir $OUT_DIR --labeled_ratio $ratio --label_split_seed $seed"
  if [[ -n "$LABEL_IDX_PATH" ]]; then
    cmd+=" --label_indices_path $LABEL_IDX_PATH"
  fi
  echo "[RUN] $cmd"
  eval "$cmd" &
}

wait_for_slots() {
  while (( \
    $(jobs -p | wc -l) >= MAX_JOBS \
  )); do
    sleep 1
  done
}

for ratio in "${RATIOS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    wait_for_slots
    launch_job "$ratio" "$seed"
  done
done

wait
echo "All sweep jobs finished."













