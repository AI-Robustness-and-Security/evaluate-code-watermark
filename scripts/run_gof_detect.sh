#!/usr/bin/env bash
# GoF vs native detection on one setting, clean and under the three code attacks.
#
# Default setting: StarCoder2-7B, HumanEvalPack C++, T=1.0, using the same
# caches as the native robustness runs. Only reads caches; writes to
# outputs/gof/{clean,robustness}/ and a summary at outputs/gof/summary.{md,csv}.
#
# Usage (from the repo root):
#   bash scripts/run_gof_detect.sh
#   ALGORITHMS="SynthID EXPEdit" bash scripts/run_gof_detect.sh
#   ATTACKS="none whitespace" bash scripts/run_gof_detect.sh
#   MAX_TASKS=5 OUTPUT_DIR=outputs/gof_smoke bash scripts/run_gof_detect.sh   # quick check
#   UNBIASED_CONTEXT=prompt bash scripts/run_gof_detect.sh                    # Unbiased with prompt context
#
# Env:
#   ALGORITHMS        default "SynthID Unbiased EXPEdit"
#   ATTACKS           default "none whitespace identifier_rename dead_code"
#   SLUG, MODEL_SLUG  cache naming parts (default humanevalpack-cpp, starcoder2-7b)
#   T_SUFFIX          cache temperature suffix: _T1 (default), _T0.6, or empty for T=0.2
#                     (T_SUFFIX= bash ...); the SynthID path adds _T0.2 itself
#   SYNTHID_CACHE / UNBIASED_CACHE / EXPEDIT_CACHE   override cache paths
#   UNBIASED_CONTEXT  completion (default, like native) or prompt
#   NEGATIVES         unwatermarked (default) or human (reference solutions; _vshuman files)
#   TESTS             default "fisher hc kuiper"
#   OUTPUT_DIR        default outputs/gof
#   MAX_TASKS         optional, score only the first N tasks
#   SKIP_EXISTING     1 to skip runs whose output JSON already exists

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ALGORITHMS="${ALGORITHMS:-SynthID Unbiased EXPEdit}"
ATTACKS="${ATTACKS:-none whitespace identifier_rename dead_code}"
SLUG="${SLUG:-humanevalpack-cpp}"
MODEL_SLUG="${MODEL_SLUG:-starcoder2-7b}"
T_SUFFIX="${T_SUFFIX-_T1}"
# Shared caches drop the suffix at T=0.2; the SynthID top-k caches always carry one.
SYNTHID_T_SUFFIX="${T_SUFFIX:-_T0.2}"
SYNTHID_CACHE="${SYNTHID_CACHE:-outputs/generations_topk_perkey/SynthID_${SLUG}_${MODEL_SLUG}_n20${SYNTHID_T_SUFFIX}_topk40_nonucleus_perkey.json}"
UNBIASED_CACHE="${UNBIASED_CACHE:-outputs/generations/Unbiased_${SLUG}_${MODEL_SLUG}_n20${T_SUFFIX}.json}"
EXPEDIT_CACHE="${EXPEDIT_CACHE:-outputs/generations/EXPEdit_${SLUG}_${MODEL_SLUG}_n20${T_SUFFIX}.json}"
UNBIASED_CONTEXT="${UNBIASED_CONTEXT:-completion}"
NEGATIVES="${NEGATIVES:-unwatermarked}"
TESTS="${TESTS:-fisher hc kuiper}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/gof}"
MAX_TASKS="${MAX_TASKS:-}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
LOG_DIR="${LOG_DIR:-outputs/logs/gof}"
mkdir -p "$LOG_DIR"

cache_for() {
  case "$1" in
    SynthID) echo "$SYNTHID_CACHE" ;;
    Unbiased) echo "$UNBIASED_CACHE" ;;
    EXPEdit) echo "$EXPEDIT_CACHE" ;;
    *) echo "unknown algorithm $1" >&2; return 1 ;;
  esac
}

# Mirrors experiments.run_gof_detect.output_path for SKIP_EXISTING.
expected_output() {
  local alg="$1" attack="$2" cache="$3"
  python3 - "$alg" "$attack" "$cache" "$OUTPUT_DIR" "$UNBIASED_CONTEXT" "$NEGATIVES" <<'PY'
import json, sys
from argparse import Namespace
sys.path.insert(0, ".")
from experiments.run_gof_detect import output_path
alg, attack, cache, out_dir, ctx, neg = sys.argv[1:7]
meta = json.load(open(cache))["meta"]
args = Namespace(algorithm=alg, attack=attack, output_dir=out_dir, unbiased_context=ctx, negatives=neg)
print(output_path(args, meta))
PY
}

EXTRA=()
[[ -n "$MAX_TASKS" ]] && EXTRA+=(--max_tasks "$MAX_TASKS")

for alg in $ALGORITHMS; do
  cache="$(cache_for "$alg")"
  if [[ ! -f "$cache" ]]; then
    echo "missing cache for $alg: $cache" >&2
    exit 1
  fi
  for attack in $ATTACKS; do
    if [[ "$SKIP_EXISTING" == "1" ]]; then
      out="$(expected_output "$alg" "$attack" "$cache")"
      if [[ -f "$out" ]]; then
        echo "======== skip (exists) $alg $attack: $out"
        continue
      fi
    fi
    neg_tag=""
    [[ "$NEGATIVES" == "human" ]] && neg_tag="_vshuman"
    log="$LOG_DIR/gof_${alg}_${SLUG}_${MODEL_SLUG}${T_SUFFIX}_${attack}${neg_tag}.log"
    echo "======== $(date -u +%Y-%m-%dT%H:%M:%SZ)  start GoF $alg $attack ========"
    # shellcheck disable=SC2086
    python -m experiments.run_gof_detect \
      --algorithm "$alg" \
      --generations_path "$cache" \
      --attack "$attack" \
      --tests $TESTS \
      --unbiased_context "$UNBIASED_CONTEXT" \
      --negatives "$NEGATIVES" \
      --output_dir "$OUTPUT_DIR" \
      "${EXTRA[@]}" \
      2>&1 | tee "$log"
  done
done

python scripts/summarize_gof.py --gof_dir "$OUTPUT_DIR" --out "$OUTPUT_DIR/summary"
