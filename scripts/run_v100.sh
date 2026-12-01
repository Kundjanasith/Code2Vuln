#!/usr/bin/env bash
# Experiment grid for the V100 (32 GB). Run from the emse/ directory:
#   SPLITS=data/splits bash scripts/run_v100.sh main      # RQ2: 4 models x 2 splits x 3 seeds
#   SPLITS=data/splits bash scripts/run_v100.sh ablation  # RQ3: target / negatives / input length
#   SPLITS=data/splits bash scripts/run_v100.sh llm       # RQ2: Qwen2.5-Coder-7B LoRA + zero/few-shot (needs peft)
#   SPLITS=data/splits bash scripts/run_v100.sh rq5       # RQ5: best model on the naive random split
# Finished runs (predictions_test.jsonl present) are skipped, so the script can be re-run after interruption.
set -euo pipefail
SPLITS=${SPLITS:-data/splits}
RUNS=${RUNS:-runs}
MODE=${1:-main}

# Slurm job arrays: LIST=1 prints one run name per line (no training); TASK_ID=k runs only the k-th run (0-based).
N=0
run0() {  # run0 <name> <args...>   (TRAIN=train_causal_lm.py for decoder-only models)
  local name=$1; shift
  local out="$RUNS/$name"
  local idx=$N; N=$((N + 1))
  if [[ -n ${LIST:-} ]]; then echo "$idx $name"; return; fi
  if [[ -n ${TASK_ID:-} && $idx -ne $TASK_ID ]]; then return; fi
  if [[ -f "$out/predictions_test.jsonl" ]]; then echo "skip $name"; return; fi
  echo "=== $name  $(date)"
  python scripts/${TRAIN:-train_seq2seq.py} --out "$out" "$@" > "$RUNS/$name.log" 2>&1
  python scripts/evaluate.py "$out/predictions_test.jsonl" --bertscore --json "$out/metrics.json" >> "$RUNS/$name.log" 2>&1
  if [[ -n ${CLEAN_CKPT:-} ]]; then rm -rf "$out/ckpt"; fi  # free disk (Kaggle: 20 GB); predictions + metrics are kept
}
run() { run0 "$@"; }
mkdir -p "$RUNS"

# BS770 overrides the 770m batch on 16 GB GPUs, e.g. BS770="--bs 1 --grad_accum 8 --grad_ckpt --optim adamw_torch_fused" (same effective batch of 8)
bs_for() { [[ $1 == *770m* ]] && echo "${BS770:---bs 4 --grad_accum 2}" || echo "--bs 8"; }

if [[ $MODE == main ]]; then
  for model in Salesforce/codet5-small Salesforce/codet5-base Salesforce/codet5p-220m Salesforce/codet5p-770m; do
    for split in repo_disjoint temporal; do
      for seed in 1 2 3; do
        run "$(basename $model)_${split}_cwe_s${seed}" --model $model --split_dir $SPLITS/$split \
            --target cwe_summary --seed $seed $(bs_for $model)
      done
    done
  done
fi

if [[ $MODE == ablation ]]; then
  # Set BEST to the best model from the main grid (e.g. BEST=Salesforce/codet5p-220m)
  BEST=${BEST:-Salesforce/codet5p-220m}
  b=$(basename $BEST)
  for seed in 1 2 3; do
    run "${b}_repo_disjoint_summaryonly_s${seed}" --model $BEST --split_dir $SPLITS/repo_disjoint --target summary --seed $seed $(bs_for $BEST)
    run "${b}_repo_disjoint_cwe_neg_s${seed}" --model $BEST --split_dir $SPLITS/repo_disjoint --target cwe_summary --negatives --seed $seed $(bs_for $BEST)
    for len in 256 1024; do
      run "${b}_repo_disjoint_cwe_len${len}_s${seed}" --model $BEST --split_dir $SPLITS/repo_disjoint --target cwe_summary \
          --max_src_len $len --seed $seed $(bs_for $BEST)
    done
  done
fi

if [[ $MODE == llm ]]; then
  # Same splits, target, max_src_len and early-stopping rule as the seq2seq grid.
  # Zero-shot is greedy and deterministic: one run per split. Few-shot seeds change the exemplars.
  # LoRA: roughly 2-4 h per run on one V100; seed 1 of both splits runs first.
  QWEN=${QWEN:-Qwen/Qwen2.5-Coder-7B-Instruct}
  q=qwen2.5-coder-7b
  export TRAIN=train_causal_lm.py
  # LLM_EXTRA is appended to every LLM run, e.g. LLM_EXTRA="--load_4bit" on 16 GB GPUs (Kaggle T4)
  run() { run0 "$@" ${LLM_EXTRA:-}; }
  for split in repo_disjoint temporal; do
    run "${q}_zeroshot_${split}_cwe" --mode zeroshot --model $QWEN --split_dir $SPLITS/$split --target cwe_summary
    for seed in 1 2 3; do
      run "${q}_fewshot3_${split}_cwe_s${seed}" --mode fewshot --k 3 --model $QWEN --split_dir $SPLITS/$split \
          --target cwe_summary --seed $seed
    done
  done
  for seed in 1 2 3; do
    for split in repo_disjoint temporal; do
      run "${q}_lora_${split}_cwe_s${seed}" --mode lora --model $QWEN --split_dir $SPLITS/$split \
          --target cwe_summary --seed $seed
    done
  done
fi

if [[ $MODE == rq5 ]]; then
  # Naive random split for the leakage comparison; compare with the same model's repo_disjoint/temporal runs.
  BEST=${BEST:-Salesforce/codet5p-220m}
  for seed in 1 2 3; do
    run "$(basename $BEST)_random_cwe_s${seed}" --model $BEST --split_dir $SPLITS/random --target cwe_summary \
        --seed $seed $(bs_for $BEST)
  done
fi
