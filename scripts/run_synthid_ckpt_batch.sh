#!/usr/bin/env bash
# Sequential SynthID run_detectability_ckpt jobs.
# Full matrix for future re-runs. Jobs already finished in
# outputs/detectability/clean/ are commented — uncomment to redo.
# Resume-safe: re-run after a crash; do not pass --force_regenerate.
#
# Usage (from evaluate-code-watermark/):
#   bash scripts/run_synthid_ckpt_batch.sh
# Extra flags are appended to every job:
#   bash scripts/run_synthid_ckpt_batch.sh --dtype float32

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QWEN="Qwen/Qwen2.5-Coder-7B"
OPENCODER="infly/OpenCoder-1.5B-Instruct"
STARCODER="bigcode/starcoder2-7b"

SHARED=(
  --algorithm SynthID
  --max_samples 500
  --n_samples 20
  --detector native
  --rule target_fpr
  --target_fpr 0.01
  --from_huggingface
)

LOG_DIR="${LOG_DIR:-outputs/logs}"
mkdir -p "$LOG_DIR"

EXTRA=("$@")

run_job() {
  local label="$1"
  shift
  local log="$LOG_DIR/${label}.log"
  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  start ${label} ========"
  echo "command: python -m experiments.run_detectability_ckpt ${SHARED[*]} $* ${EXTRA[*]-}"
  echo "log: ${log}"
  python -m experiments.run_detectability_ckpt \
    "${SHARED[@]}" \
    "$@" \
    "${EXTRA[@]}" \
    2>&1 | tee -a "$log"
  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  done  ${label} ========"
}

# --- HumanEval (Qwen, OpenCoder-Instruct, StarCoder2) ---
# Already done:
run_job "SynthID_humaneval_Qwen2.5-Coder-7B" \
  --dataset humaneval --model "$QWEN"
run_job "SynthID_humaneval_OpenCoder-1.5B-Instruct" \
  --dataset humaneval --model "$OPENCODER"
run_job "SynthID_humaneval_starcoder2-7b" \
  --dataset humaneval --model "$STARCODER"

# --- MBPP (Qwen, OpenCoder-Instruct, StarCoder2) ---
# Already done:
run_job "SynthID_mbpp_Qwen2.5-Coder-7B" \
  --dataset mbpp --model "$QWEN"
run_job "SynthID_mbpp_OpenCoder-1.5B-Instruct" \
  --dataset mbpp --model "$OPENCODER"
run_job "SynthID_mbpp_starcoder2-7b" \
  --dataset mbpp --model "$STARCODER"

# --- HumanEvalPack java/cpp/js (Qwen, OpenCoder-Instruct) ---
# Already done:
run_job "SynthID_humanevalpack-java_Qwen2.5-Coder-7B" \
  --dataset humanevalpack --language java --model "$QWEN"
run_job "SynthID_humanevalpack-java_OpenCoder-1.5B-Instruct" \
  --dataset humanevalpack --language java --model "$OPENCODER"
run_job "SynthID_humanevalpack-cpp_Qwen2.5-Coder-7B" \
  --dataset humanevalpack --language cpp --model "$QWEN"
run_job "SynthID_humanevalpack-cpp_OpenCoder-1.5B-Instruct" \
  --dataset humanevalpack --language cpp --model "$OPENCODER"
run_job "SynthID_humanevalpack-js_Qwen2.5-Coder-7B" \
  --dataset humanevalpack --language js --model "$QWEN"
run_job "SynthID_humanevalpack-js_OpenCoder-1.5B-Instruct" \
  --dataset humanevalpack --language js --model "$OPENCODER"

# --- DS-1000 numpy (Qwen, OpenCoder-Instruct) ---
run_job "SynthID_ds1000-numpy_Qwen2.5-Coder-7B" \
  --dataset ds1000 --library numpy --model "$QWEN"
run_job "SynthID_ds1000-numpy_OpenCoder-1.5B-Instruct" \
  --dataset ds1000 --library numpy --model "$OPENCODER"

echo "All jobs finished."
