#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
lab=/home/user/Dete-UIE
out="$lab/runs/p2"
python=/home/user/Conda/CDF_FFT/bin/python
export PYTHONPATH="$lab/deps"
export YOLO_CONFIG_DIR="$lab/p2_config"
export CUDA_VISIBLE_DEVICES="$1"
mkdir -p "$out" "$YOLO_CONFIG_DIR"

exec 9>"$out/queue.lock"
if ! flock -n 9; then
    printf '%s Another P2 queue holds the lock\n' "$(date -Is)"
    exit 1
fi
phase=boot
trap 'status=$?; printf "%s FAILED %s status=%s\n" "$(date -Is)" "$phase" "$status"; exit "$status"' ERR
printf '%s START %s gpu=%s\n' "$(date -Is)" "$(git rev-parse HEAD)" "$CUDA_VISIBLE_DEVICES"

phase=legacy_diagnostics
diagnostics="$out/legacy_val"
if [[ ! -s "$diagnostics/diagnostics.json" ]]; then
    mkdir -p "$diagnostics"
    "$python" -u diagnose_p2.py --out "$diagnostics" >> "$diagnostics/run.log" 2>&1
fi
printf '%s DONE %s\n' "$(date -Is)" "$phase"

for arm in R0 R2 R6; do
    phase="$arm"_training
    run="$out/$arm"_seed42
    if [[ ! -s "$run/complete.json" ]]; then
        mkdir -p "$run"
        printf '%s START %s\n' "$(date -Is)" "$phase"
        "$python" -u train_p2.py "$arm" --out "$run" >> "$run/train.log" 2>&1
    fi
    printf '%s DONE %s\n' "$(date -Is)" "$phase"
done
for arm in R0 R2 R6; do
    phase="$arm"_validation_and_efficiency
    run="$out/$arm"_seed42
    if [[ ! -s "$run/posteval/robustness.json" || ! -s "$run/posteval/efficiency.json" ]]; then
        printf '%s START %s\n' "$(date -Is)" "$phase"
        "$python" -u evaluate_p2.py "$run" >> "$run/evaluate.log" 2>&1
    fi
    printf '%s DONE %s\n' "$(date -Is)" "$phase"
done
phase=summary
"$python" summarize_p2.py "$out"
printf '%s COMPLETE P2 primary matrix\n' "$(date -Is)"
