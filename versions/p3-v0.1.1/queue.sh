#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/home/user/Dete-UIE/deps
export CUDA_VISIBLE_DEVICES="${1:-0}"
export YOLO_CONFIG_DIR=/home/user/Dete-UIE/p2_config
out=/home/user/Dete-UIE/runs/p3-v0.1.0
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 2
for stage in rank fit export detect compare; do
  test ! -f "$out/$stage.done" || continue
  echo "$(date -Is) START $stage"
  /home/user/Conda/CDF_FFT/bin/python -u experiment.py "$stage"
  touch "$out/$stage.done"
  echo "$(date -Is) DONE $stage"
done
