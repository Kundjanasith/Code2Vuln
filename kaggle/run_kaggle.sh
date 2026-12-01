#!/bin/bash
# Run a list of grid tasks on Kaggle's 2 x T4, one task per GPU at a time.
# Usage: BUDGET_H=11 bash kaggle/run_kaggle.sh <mode> <task ids...>     e.g.  bash kaggle/run_kaggle.sh main 0 1 2 3
# Task ids: `LIST=1 bash scripts/run_v100.sh <mode>`. After BUDGET_H hours, unfinished runs are stopped so
# that Kaggle (12 h hard limit) still saves the finished ones.
set -uo pipefail
MODE=$1; shift
export RUNS=${RUNS:-/kaggle/working/runs} SPLITS=${SPLITS:-data/splits} CLEAN_CKPT=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$RUNS"
NGPU=$(nvidia-smi -L | wc -l); echo "GPUs: $NGPU"; nvidia-smi -L
worker() {  # worker <gpu> <ids...>
  local g=$1; shift
  for id in "$@"; do
    local t0=$SECONDS
    CUDA_VISIBLE_DEVICES=$g TASK_ID=$id bash scripts/run_v100.sh "$MODE"
    local name; name=$(LIST=1 bash scripts/run_v100.sh "$MODE" | awk -v i="$id" '$1 == i {print $2}')
    if [[ -f "$RUNS/$name/metrics.json" ]]; then
      echo "gpu$g task $id $name OK in $(( (SECONDS - t0) / 60 )) min" | tee -a "$RUNS/timing.txt"
    else
      echo "gpu$g task $id $name FAILED after $(( (SECONDS - t0) / 60 )) min; last log lines:" | tee -a "$RUNS/timing.txt"
      tail -n 15 "$RUNS/$name.log" 2>/dev/null
    fi
  done
}
pids=()
for ((g = 0; g < NGPU; g++)); do
  mine=(); i=0
  for id in "$@"; do (( i % NGPU == g )) && mine+=("$id"); i=$((i + 1)); done
  (( ${#mine[@]} )) && { timeout "$(( ${BUDGET_H:-11} * 3600 ))" bash -c "$(declare -f worker); MODE=$MODE; worker $g ${mine[*]}" & pids+=($!); }
done
wait "${pids[@]}"
echo "=== finished runs:"; for f in "$RUNS"/*/metrics.json; do [[ -f $f ]] && basename "$(dirname "$f")"; done; true
