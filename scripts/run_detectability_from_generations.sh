#!/usr/bin/env bash
# Run detectability (native, sample index 0) on existing generation caches.
#
# Scans outputs/generations/ for PF, Unbiased, KGW, and SWEET caches
# (SynthID already done) and calls experiments.run_detectability with
# --generations_path per file.
#
# Usage (from evaluate-code-watermark/):
#   bash scripts/run_detectability_from_generations.sh
#   bash scripts/run_detectability_from_generations.sh --dtype float32
#   ALGORITHMS="PF" bash scripts/run_detectability_from_generations.sh
#   SKIP_EXISTING=1 bash scripts/run_detectability_from_generations.sh
#
# Env:
#   GENERATIONS_DIR  default: outputs/generations
#   ALGORITHMS       default: "PF Unbiased KGW SWEET" (space-separated)
#   DETECT_SAMPLE_INDEX  default: 0
#   SKIP_EXISTING    if 1, skip when clean detectability JSON already has
#                    detect_sample_index matching DETECT_SAMPLE_INDEX
#
# Sampling: each cache's meta.temperature / meta.top_p are passed through so
# T=0.6 / T=1.0 caches write *_T0.6 / *_T1 detect JSON (not the T=0.2 default).
# Missing meta fields default to 0.2 / 0.95. Extra CLI args after the script
# name still override (argparse last-wins) if you need to force a value.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GENERATIONS_DIR="${GENERATIONS_DIR:-outputs/generations}"
ALGORITHMS="${ALGORITHMS:-PF Unbiased KGW SWEET}"
DETECT_SAMPLE_INDEX="${DETECT_SAMPLE_INDEX:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
LOG_DIR="${LOG_DIR:-outputs/logs}"
DETECT_DIR="${DETECT_DIR:-outputs/detectability/clean}"

mkdir -p "$LOG_DIR" "$DETECT_DIR"

SHARED=(
  --attack none
  --detector native
  --detect_sample_index "$DETECT_SAMPLE_INDEX"
  --rule target_fpr
  --target_fpr 0.01
  --from_huggingface
  --reuse_generations
)

EXTRA=("$@")

# Build CLI args from a generation-cache JSON (null-delimited on stdout).
cache_cli_args() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8"))
meta = data.get("meta") or {}
tasks = data.get("tasks") or []

def emit(*parts):
    for part in parts:
        sys.stdout.write(str(part))
        sys.stdout.write("\0")

algorithm = meta.get("algorithm")
dataset = meta.get("dataset")
model = meta.get("model")
n_samples = meta.get("n_samples", 20)
if not algorithm or not dataset or not model:
    raise SystemExit(f"Missing meta in {p}")

emit(
    "--algorithm", algorithm,
    "--dataset", dataset,
    "--model", model,
    "--n_samples", n_samples,
    "--max_samples", max(len(tasks), 1),
    "--generations_path", str(p),
)
# Match cache sampling so generate_or_load accepts the file and outputs get
# *_T0.6 / *_T1 suffixes (defaults match experiments.common / generation_cache).
temperature = meta.get("temperature")
top_p = meta.get("top_p")
emit("--temperature", 0.2 if temperature is None else temperature)
emit("--top_p", 0.95 if top_p is None else top_p)
if meta.get("library"):
    emit("--library", meta["library"])
if meta.get("language"):
    emit("--language", meta["language"])
prompt_mode = meta.get("prompt_mode") or "completion"
if prompt_mode != "completion":
    emit("--prompt_mode", prompt_mode)
# Prefer the cache's own config (e.g. Unbiased ignore_history=0 ablation).
if meta.get("config_path"):
    emit("--config_path", meta["config_path"])
PY
}

# Expected detectability output path (for SKIP_EXISTING).
expected_detect_path() {
  python3 - "$DETECT_SAMPLE_INDEX" "$DETECT_DIR" "$1" <<'PY'
import json
import os
import sys
from pathlib import Path

detect_sample_index = int(sys.argv[1])
detect_dir = Path(sys.argv[2])
gen_path = Path(sys.argv[3])

sys.path.insert(0, os.getcwd())
from experiments.run_detectability import detectability_json_filename

data = json.loads(gen_path.read_text(encoding="utf-8"))
meta = data.get("meta") or {}


class Args:
    pass


args = Args()
args.algorithm = meta["algorithm"]
args.dataset = meta["dataset"]
args.model = meta["model"]
args.attack = "none"
args.detector = "native"
args.gof_test = "kuiper"
args.rule = "target_fpr"
args.target_fpr = 0.01
args.threshold_mode = "dynamic"
args.prompt_mode = meta.get("prompt_mode") or "completion"
args.language = meta.get("language")
args.library = meta.get("library")
args.temperature = (
    0.2 if meta.get("temperature") is None else float(meta["temperature"])
)
args.top_p = 0.95 if meta.get("top_p") is None else float(meta["top_p"])

metrics = {"threshold": 0.0}
out = detect_dir / detectability_json_filename(args, metrics)
print(out)
PY
}

should_skip() {
  local out="$1"
  [[ "$SKIP_EXISTING" == "1" && -f "$out" ]] || return 1
  python3 - "$out" "$DETECT_SAMPLE_INDEX" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
want = int(sys.argv[2])
data = json.loads(out.read_text(encoding="utf-8"))
got = data.get("detect_sample_index")
# Treat null as "all samples" — do not skip if we want a single index.
sys.exit(0 if got == want else 1)
PY
}

run_job() {
  local gen_path="$1"
  local base
  base="$(basename "$gen_path" .json)"
  local log="$LOG_DIR/detect_${base}.log"
  local out_path
  out_path="$(expected_detect_path "$gen_path")"

  if should_skip "$out_path"; then
    echo "======== skip (exists) ${base} ========"
    echo "  output: ${out_path}"
    return 0
  fi

  mapfile -d '' -t CACHE_ARGS < <(cache_cli_args "$gen_path")

  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  start detect ${base} ========"
  echo "generations: ${gen_path}"
  echo "command: python -m experiments.run_detectability ${SHARED[*]} ${CACHE_ARGS[*]} ${EXTRA[*]-}"
  echo "log: ${log}"

  python -m experiments.run_detectability \
    "${SHARED[@]}" \
    "${CACHE_ARGS[@]}" \
    "${EXTRA[@]}" \
    2>&1 | tee -a "$log"

  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  done  detect ${base} ========"
}

shopt -s nullglob
gen_files=()
for alg in $ALGORITHMS; do
  for f in "$GENERATIONS_DIR/${alg}"_*.json; do
    gen_files+=("$f")
  done
done
IFS=$'\n' gen_files=($(printf '%s\n' "${gen_files[@]}" | sort))
unset IFS

if [[ ${#gen_files[@]} -eq 0 ]]; then
  echo "No generation caches found in ${GENERATIONS_DIR} for: ${ALGORITHMS}"
  exit 1
fi

echo "Found ${#gen_files[@]} generation cache(s) for: ${ALGORITHMS}"
for gen_path in "${gen_files[@]}"; do
  run_job "$gen_path"
done

echo "All detectability jobs finished."
