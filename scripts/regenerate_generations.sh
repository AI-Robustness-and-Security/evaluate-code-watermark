#!/usr/bin/env bash
# Rebuild every generation cache with batched, re-keyed, temperature-consistent
# sampling (cache_version 2).
#
# Version-1 caches were drawn one sample at a time under a single watermark key,
# so PF and Unbiased produced 20 byte-identical completions per prompt, and
# Unbiased / EXPEdit effectively sampled at T=1.0 while the baseline used 0.2.
# generate_or_load now rejects version-1 caches outright, so everything
# downstream (quality, detectability, tables) has to be recomputed from these.
#
# The job list is taken from the caches already on disk, so the algorithm /
# dataset / model / language grid matches what was published before.
#
# Usage (from evaluate-code-watermark/):
#   bash scripts/regenerate_generations.sh
#   bash scripts/regenerate_generations.sh --dtype float32
#   ALGORITHMS="PF Unbiased" bash scripts/regenerate_generations.sh
#   DRY_RUN=1 bash scripts/regenerate_generations.sh
#
# Resumable: caches already at version 2 are skipped, so an interrupted run can
# simply be restarted.
#
# Env:
#   GENERATIONS_DIR  default: outputs/generations
#   ARCHIVE_DIR      default: outputs/generations_v1 (old caches moved here)
#   ALGORITHMS       optional space-separated cache-stem prefix filter
#   GEN_BATCH_SIZE   default: 20 (sequences per generate; lower if 7B models OOM)
#   TEMPERATURE      default: 0.2
#   TOP_P            default: 0.95
#   MAX_NEW_TOKENS   default: 200
#   DRY_RUN          if 1, print the commands and exit

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GENERATIONS_DIR="${GENERATIONS_DIR:-outputs/generations}"
ARCHIVE_DIR="${ARCHIVE_DIR:-outputs/generations_v1}"
ALGORITHMS="${ALGORITHMS:-}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-20}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TOP_P="${TOP_P:-0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-200}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="${LOG_DIR:-outputs/logs}"

mkdir -p "$LOG_DIR" "$ARCHIVE_DIR"

SHARED=(
  --from_huggingface
  --force_regenerate
  --temperature "$TEMPERATURE"
  --top_p "$TOP_P"
  --max_new_tokens "$MAX_NEW_TOKENS"
  --gen_batch_size "$GEN_BATCH_SIZE"
)

EXTRA=("$@")

# Null-delimited run_generate args reconstructed from a cache's meta.
cache_cli_args() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
meta = data.get("meta") or {}
tasks = data.get("tasks") or []

algorithm = meta.get("algorithm")
dataset = meta.get("dataset")
model = meta.get("model")
if not algorithm or not dataset or not model:
    raise SystemExit(f"Missing meta in {path}")


def emit(*parts):
    for part in parts:
        sys.stdout.write(str(part))
        sys.stdout.write("\0")


emit(
    "--algorithm", algorithm,
    "--dataset", dataset,
    "--model", model,
    "--n_samples", meta.get("n_samples", 20),
    "--max_samples", max(len(tasks), 1),
    "--generations_path", str(path),
)
if meta.get("library"):
    emit("--library", meta["library"])
if meta.get("language"):
    emit("--language", meta["language"])
if meta.get("seed") is not None:
    emit("--seed", meta["seed"])
prompt_mode = meta.get("prompt_mode") or "completion"
if prompt_mode != "completion":
    emit("--prompt_mode", prompt_mode)
PY
}

cache_version() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

try:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (json.JSONDecodeError, OSError):
    print(0)
else:
    print(int((data.get("meta") or {}).get("cache_version", 1)))
PY
}

# detect_ckpt artifacts use _n{n}_m{max}; shared caches end at _n{n}.json.
is_shared_cache() {
  [[ ! "$(basename "$1")" =~ _n[0-9]+_m[0-9]+ ]]
}

run_job() {
  local gen_path="$1"
  local base
  base="$(basename "$gen_path" .json)"

  if ! is_shared_cache "$gen_path"; then
    echo "======== skip (detect_ckpt artifact) ${base} ========"
    return 0
  fi

  local version
  version="$(cache_version "$gen_path")"
  if [[ "$version" == "2" ]]; then
    echo "======== skip (already version 2) ${base} ========"
    return 0
  fi

  mapfile -d '' -t CACHE_ARGS < <(cache_cli_args "$gen_path")

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "python -m experiments.run_generate ${SHARED[*]} ${CACHE_ARGS[*]} ${EXTRA[*]-}"
    return 0
  fi

  # Keep the v1 cache: it backs the currently published tables.
  cp -n "$gen_path" "$ARCHIVE_DIR/$(basename "$gen_path")"

  local log="$LOG_DIR/regen_${base}.log"
  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  start regen ${base} ========"
  echo "log: ${log}"

  python -m experiments.run_generate \
    "${SHARED[@]}" \
    "${CACHE_ARGS[@]}" \
    "${EXTRA[@]}" \
    2>&1 | tee -a "$log"

  echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  done  regen ${base} ========"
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

echo "Found ${#gen_files[@]} cache(s) to consider in ${GENERATIONS_DIR}"
failed=0
for gen_path in "${gen_files[@]}"; do
  if ! run_job "$gen_path"; then
    echo "FAILED: ${gen_path}" >&2
    failed=$((failed + 1))
  fi
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run only; no caches were rewritten."
  exit 0
fi

echo
python3 scripts/report_generation_diversity.py "$GENERATIONS_DIR"/*.json || true

if [[ "$failed" -gt 0 ]]; then
  echo "${failed} job(s) failed." >&2
  exit 1
fi

echo "All generation caches regenerated. Now rerun:"
echo "  bash scripts/run_quality_from_generations.sh"
echo "  bash scripts/run_detectability_from_generations.sh"
