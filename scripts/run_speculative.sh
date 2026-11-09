#!/usr/bin/env bash
# RQ4: watermarked speculative sampling, then quality, detection and a summary.
#
# Default grid: KGW, SynthID, Unbiased, EXPEdit on HumanEval and HumanEvalPack C++,
# StarCoder2-7B target + StarCoder2-3B draft, T=1.0, 5 samples per task, gamma=4.
# Caches go to outputs/generations_sps/g<gamma>/, scores to outputs/sps/g<gamma>/;
# existing caches and results are never touched.
#
# Usage (from the repo root):
#   bash scripts/run_speculative.sh
#   ALGORITHMS="KGW EXPEdit" bash scripts/run_speculative.sh
#   STAGES="generate" bash scripts/run_speculative.sh          # only generate
#   STAGES="quality detect summary" bash scripts/run_speculative.sh
#   GAMMA=8 ALGORITHMS=KGW DATASETS="humaneval" bash scripts/run_speculative.sh
#   MAX_SAMPLES=3 N_SAMPLES=2 GEN_DIR=/tmp/sps EVAL_DIR=/tmp/sps_eval bash scripts/run_speculative.sh
#   DRAFT_WATERMARK=1 ALGORITHMS="Unbiased EXPEdit" bash scripts/run_speculative.sh
#   MSE=1 ALGORITHMS="SynthID Unbiased EXPEdit" bash scripts/run_speculative.sh
#
# Env:
#   ALGORITHMS   default "KGW SynthID Unbiased EXPEdit"
#   DATASETS     default "humaneval humanevalpack-cpp" (humanevalpack-<lang> or ds1000-numpy also work)
#   STAGES       default "generate quality detect summary"
#   MODEL, DRAFT_MODEL, GAMMA, N_SAMPLES, TEMPERATURE, MAX_SAMPLES, BASELINE_SAMPLES
#   DRAFT_WATERMARK  1 = watermark the draft with the target's code (Hu & Huang, 2024,
#                "maintain watermark strength"); default 0
#   MSE          1 = watermarked draft verified against the unwatermarked models (Hu & Huang,
#                "maintain sampling efficiency"; SynthID, Unbiased, EXPEdit only); default 0
#   GEN_DIR      default outputs/generations_sps/g<GAMMA> (g<GAMMA>_dwm with DRAFT_WATERMARK=1,
#                g<GAMMA>_mse with MSE=1)
#   EVAL_DIR     default outputs/sps/g<GAMMA> (same suffixes)
#   HF_HUB_OFFLINE  default 1 (models must be cached; set 0 for the first download)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ALGORITHMS="${ALGORITHMS:-KGW SynthID Unbiased EXPEdit}"
DATASETS="${DATASETS:-humaneval humanevalpack-cpp}"
STAGES="${STAGES:-generate quality detect summary}"
MODEL="${MODEL:-bigcode/starcoder2-7b}"
DRAFT_MODEL="${DRAFT_MODEL:-bigcode/starcoder2-3b}"
GAMMA="${GAMMA:-4}"
N_SAMPLES="${N_SAMPLES:-5}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
BASELINE_SAMPLES="${BASELINE_SAMPLES:-1}"
DRAFT_WATERMARK="${DRAFT_WATERMARK:-0}"
MSE="${MSE:-0}"
if [[ "$MSE" == "1" ]]; then
  RUN_TAG="g${GAMMA}_mse"
  DRAFT_FLAGS="--mse"
elif [[ "$DRAFT_WATERMARK" == "1" ]]; then
  RUN_TAG="g${GAMMA}_dwm"
  DRAFT_FLAGS="--draft_watermark"
else
  RUN_TAG="g${GAMMA}"
  DRAFT_FLAGS=""
fi
GEN_DIR="${GEN_DIR:-outputs/generations_sps/${RUN_TAG}}"
EVAL_DIR="${EVAL_DIR:-outputs/sps/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-$EVAL_DIR/logs}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-$HF_HUB_OFFLINE}"
export HF_ALLOW_CODE_EVAL=1
mkdir -p "$GEN_DIR" "$EVAL_DIR" "$LOG_DIR"

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

dataset_args() {
  # humaneval | mbpp | humanevalpack-<lang> | ds1000-<lib>  ->  run_speculative flags
  case "$1" in
    humanevalpack-*) echo "--dataset humanevalpack --language ${1#humanevalpack-}" ;;
    ds1000-*) echo "--dataset ds1000 --library ${1#ds1000-}" ;;
    *) echo "--dataset $1" ;;
  esac
}

default_max_samples() {
  case "$1" in
    mbpp) echo 257 ;;
    ds1000-*) echo 220 ;;
    *) echo 164 ;;
  esac
}

if has_stage generate; then
  for alg in $ALGORITHMS; do
    for ds in $DATASETS; do
      max="${MAX_SAMPLES:-$(default_max_samples "$ds")}"
      echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  SpS generate $alg $ds (gamma=$GAMMA, draft_watermark=$DRAFT_WATERMARK, mse=$MSE) ========"
      # shellcheck disable=SC2046,SC2086
      python -m experiments.run_speculative --algorithm "$alg" $(dataset_args "$ds") \
        --max_samples "$max" --model "$MODEL" --draft_model "$DRAFT_MODEL" --gamma "$GAMMA" $DRAFT_FLAGS \
        --n_samples "$N_SAMPLES" --baseline_samples "$BASELINE_SAMPLES" \
        --temperature "$TEMPERATURE" --output_dir "$GEN_DIR" \
        2>&1 | tee -a "$LOG_DIR/generate_${alg}_${ds}.log"
    done
  done
fi

if has_stage quality; then
  GENERATIONS_DIR="$GEN_DIR" ALGORITHMS="$ALGORITHMS" PASS_K="1" SKIP_EXISTING=1 \
  QUALITY_DIR="$EVAL_DIR/quality" LOG_DIR="$LOG_DIR" \
    bash scripts/run_quality_from_generations.sh --output_dir "$EVAL_DIR"
fi

if has_stage detect; then
  for fpr in 0.01 0.05; do
    # SKIP_EXISTING=0: the batch script's skip check only knows the 1% filename.
    GENERATIONS_DIR="$GEN_DIR" ALGORITHMS="$ALGORITHMS" SKIP_EXISTING=0 \
    DETECT_DIR="$EVAL_DIR/detectability/clean" LOG_DIR="$LOG_DIR" \
      bash scripts/run_detectability_from_generations.sh --output_dir "$EVAL_DIR" --target_fpr "$fpr"
  done
fi

if has_stage summary; then
  python scripts/summarize_speculative.py --gen_dir "$GEN_DIR" --eval_dir "$EVAL_DIR"
fi
