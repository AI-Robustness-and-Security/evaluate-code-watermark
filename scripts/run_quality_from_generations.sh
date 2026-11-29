#!/usr/bin/env bash
# Run Pass@k quality (RQ1) on existing generation caches.
#
# Scans outputs/generations/*.json and calls experiments.run_quality with
# --generations_path per cache (no regeneration when --reuse_generations).
#
# Usage (from evaluate-code-watermark/):
#   bash scripts/run_quality_from_generations.sh
#   bash scripts/run_quality_from_generations.sh --dtype float32
#   ALGORITHMS="SynthID PF" bash scripts/run_quality_from_generations.sh
#   SKIP_EXISTING=1 bash scripts/run_quality_from_generations.sh
#
# ALGORITHMS entries are cache-stem prefixes matched as "{entry}_*.json", so a
# longer prefix narrows to one dataset/language:
#   ALGORITHMS="PF_humanevalpack-cpp SynthID_humanevalpack-cpp" \
#     bash scripts/run_quality_from_generations.sh
#
# Env:
#   GENERATIONS_DIR   default: outputs/generations
#   ALGORITHMS        optional space-separated cache-stem prefix filter
#                     (default: all caches)
#   PASS_K            default: "1 10"
#   QUALITY_DIR       default: outputs/quality
#   SKIP_EXISTING     if 1, skip when matching quality JSON already exists
#
# Sampling: each cache's meta.temperature / meta.top_p are passed through so
# T=0.6 / T=1.0 caches write *_pass_T0.6 / *_pass_T1 JSON (not the T=0.2
# default). Missing meta fields default to 0.2 / 0.95. Extra CLI args after
# the script name still override (argparse last-wins) if needed.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_ALLOW_CODE_EVAL="${HF_ALLOW_CODE_EVAL:-1}"

GENERATIONS_DIR="${GENERATIONS_DIR:-outputs/generations}"
ALGORITHMS="${ALGORITHMS:-}"
PASS_K="${PASS_K:-1 10}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
LOG_DIR="${LOG_DIR:-outputs/logs}"
QUALITY_DIR="${QUALITY_DIR:-outputs/quality}"

mkdir -p "$LOG_DIR" "$QUALITY_DIR"

# shellcheck disable=SC2206
PASS_K_ARGS=(--pass_k $PASS_K)

SHARED=(
  --from_huggingface
  --reuse_generations
  "${PASS_K_ARGS[@]}"
)

EXTRA=("$@")

# Return 0 if path is a shared generations cache; else print reason to stderr and return 1.
validate_generation_cache() {
  python3 - "$1" <<'PY'
import json
import re
import sys
from pathlib import Path

p = Path(sys.argv[1])
name = p.name

# detect_ckpt stems use _n{n}_m{max_samples}; shared caches use _n{n}.json only.
if re.search(r"_n\d+_m\d+", name):
    print(
        f"skip {p}: looks like a detect_ckpt artifact (_n*_m* in name), not a "
        f"generations cache. Move to outputs/detect_ckpt/*.jsonl or finish "
        f"run_detectability_ckpt to write outputs/generations/*.json.",
        file=sys.stderr,
    )
    sys.exit(1)

text = p.read_text(encoding="utf-8").strip()
if not text:
    print(f"skip {p}: empty file", file=sys.stderr)
    sys.exit(1)

try:
    data = json.loads(text)
except json.JSONDecodeError as exc:
    # JSONL checkpoint records (kind / sample_index) sometimes land in generations/.
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        try:
            first = json.loads(lines[0])
        except json.JSONDecodeError:
            first = {}
        if first.get("kind") in ("watermarked", "unwatermarked") and "sample_index" in first:
            print(
                f"skip {p}: JSONL detect_ckpt checkpoint (not a generations cache). "
                f"Expected outputs/generations/{{alg}}_{{dataset}}_{{model}}_n{{k}}.json "
                f"with meta + tasks.",
                file=sys.stderr,
            )
            sys.exit(1)
    print(f"skip {p}: invalid JSON ({exc})", file=sys.stderr)
    sys.exit(1)

meta = data.get("meta") or {}
tasks = data.get("tasks")
if not meta.get("algorithm") or not meta.get("dataset") or not meta.get("model"):
    print(f"skip {p}: missing meta.algorithm/dataset/model", file=sys.stderr)
    sys.exit(1)
if not isinstance(tasks, list) or not tasks:
    print(f"skip {p}: missing or empty tasks[]", file=sys.stderr)
    sys.exit(1)
PY
}

# Build CLI args from a generation-cache JSON (null-delimited on stdout).
cache_cli_args() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
try:
    data = json.loads(text)
except json.JSONDecodeError as exc:
    raise SystemExit(f"Invalid JSON cache {p}: {exc}") from exc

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
# *_pass_T0.6 / *_pass_T1 suffixes (defaults match experiments.common).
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

# Expected quality output path (for SKIP_EXISTING).
expected_quality_path() {
  python3 - "$QUALITY_DIR" "$PASS_K" "$1" <<'PY'
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

quality_dir = Path(sys.argv[1])
pass_k = [int(x) for x in sys.argv[2].split()]
gen_path = Path(sys.argv[3])

sys.path.insert(0, os.getcwd())
from experiments.run_quality import _quality_json_name

data = json.loads(gen_path.read_text(encoding="utf-8"))
meta = data.get("meta") or {}

args = Namespace(
    algorithm=meta["algorithm"],
    dataset=meta["dataset"],
    model=meta["model"],
    n_samples=meta.get("n_samples", 20),
    language=meta.get("language"),
    library=meta.get("library"),
    prompt_mode=meta.get("prompt_mode") or "completion",
    pass_k=pass_k,
    temperature=(
        0.2 if meta.get("temperature") is None else float(meta["temperature"])
    ),
    top_p=0.95 if meta.get("top_p") is None else float(meta["top_p"]),
)
out = quality_dir / _quality_json_name(args)
print(out)
PY
}

should_skip() {
  local out="$1"
  [[ "$SKIP_EXISTING" == "1" && -f "$out" ]] || return 1
}

run_job() {
  local gen_path="$1"
  local base
  base="$(basename "$gen_path" .json)"

  if ! validate_generation_cache "$gen_path"; then
    return 0
  fi

  local log="$LOG_DIR/quality_${base}.log"
  local out_path
  out_path="$(expected_quality_path "$gen_path")"

  if should_skip "$out_path"; then
    echo "======== skip (exists) ${base} ========"
    echo "  output: ${out_path}"
    return 0
  fi

  mapfile -d '' -t CACHE_ARGS < <(cache_cli_args "$gen_path")

  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  start quality ${base} ========"
  echo "generations: ${gen_path}"
  echo "command: python -m experiments.run_quality ${SHARED[*]} ${CACHE_ARGS[*]} ${EXTRA[*]-}"
  echo "log: ${log}"

  python -m experiments.run_quality \
    "${SHARED[@]}" \
    "${CACHE_ARGS[@]}" \
    "${EXTRA[@]}" \
    2>&1 | tee -a "$log"

  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  done  quality ${base} ========"
}

shopt -s nullglob
gen_files=()
if [[ -n "$ALGORITHMS" ]]; then
  for alg in $ALGORITHMS; do
    for f in "$GENERATIONS_DIR/${alg}"_*.json; do
      gen_files+=("$f")
    done
  done
else
  gen_files=("$GENERATIONS_DIR"/*.json)
fi
IFS=$'\n' gen_files=($(printf '%s\n' "${gen_files[@]}" | sort))
unset IFS

if [[ ${#gen_files[@]} -eq 0 ]]; then
  echo "No generation caches found in ${GENERATIONS_DIR}"
  exit 1
fi

echo "Found ${#gen_files[@]} file(s) in ${GENERATIONS_DIR}"
failed=0
for gen_path in "${gen_files[@]}"; do
  if ! run_job "$gen_path"; then
    echo "FAILED: ${gen_path}" >&2
    failed=$((failed + 1))
  fi
done

if [[ "$failed" -gt 0 ]]; then
  echo "${failed} job(s) failed." >&2
  exit 1
fi

echo "All quality jobs finished."
