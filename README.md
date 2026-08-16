# Evaluate Code Watermark

Scaffold for evaluating text watermarks on **code generation**, adapted from [MarkLLM](https://github.com/THU-BPM/MarkLLM). The goal is to measure how well watermarking methods preserve functional correctness (Pass@k), remain detectable (including under edits), behave under code-specific conditions, and stay practical. The focus is on distortion-free watermarks for code.

Dataset field packing is checked against [code-watermark](https://github.com/TimeLovercc/code-watermark) `lm_eval` task APIs. GoF detection follows [GoF-for-Watermark-Detection](https://github.com/hwq0726/GoF-for-Watermark-Detection) (He et al., NeurIPS 2025).

## Algorithms

| Algorithm name | Load key | Package / config |
|---|---|---|
| SynthID-Text | `SynthID` | `watermark/synthid/`, `config/SynthID.json` |
| Unbiased (δ) | `Unbiased` | `watermark/unbiased/`, `config/Unbiased.json` (`"type": "delta"`) |
| EXP-Edit | `EXPEdit` | `watermark/exp_edit/`, `config/EXPEdit.json` |
| ITS-Edit | `ITSEdit` | `watermark/its_edit/`, `config/ITSEdit.json` |
| Permute-and-Flip | `PF` | `watermark/pf/`, `config/PF.json` |
| KGW / WLLM | `KGW` | `watermark/kgw/` |
| Sweet | `SWEET` | `watermark/sweet/` |

Load via:

```python
from watermark.auto_watermark import AutoWatermark
from utils.transformers_config import TransformersConfig

my_watermark = AutoWatermark.load(
    "KGW",
    algorithm_config="config/KGW.json",
    transformers_config=transformers_config,
)
```

## Install

```bash
cd evaluate-code-watermark
pip install -r requirements.txt
```

**EXPEdit / ITSEdit:** build Cython extensions once if `levenshtein` import fails. From each method’s `cython_files/` directory, run:

```bash
cd watermark/exp_edit/cython_files
# If needed, edit setup.py so cythonize(...) points at the local module
# (e.g. 'levenshtein.pyx' instead of a repo-root path like
# 'watermark/exp_edit/cython_files/levenshtein.pyx'), then:
python3 setup.py build_ext --inplace
cd -

cd watermark/its_edit/cython_files
# Same local path edit in setup.py if the build cannot find the .pyx, then:
python3 setup.py build_ext --inplace
cd -
```

Do not commit local `setup.py` path edits unless you intend to change the default for everyone; they are a common fix when building in-place from `cython_files/`.

**GoF:** needs `numpy` and `scipy` (listed in `requirements.txt`).

## SynthID: continuous vs discrete g-values

Default [`config/SynthID.json`](config/SynthID.json) uses **continuous** SynthID (`"g_distribution": "uniform"`): U[0,1] g-values per tournament layer, matching the GoF paper. This path is memory-heavy on large vocabs; the implementation chunks the lower-g probability sum, and model loading defaults to **`--dtype bfloat16`** on GPU so a 7B model fits with continuous SynthID on ~32GB cards.

**Fallback to original MarkLLM SynthID:** change the config (or pass a copy via `--config_path`) to `"g_distribution": "bernoulli"` and use `--detector native`. GoF (`--detector gof`) requires continuous/`uniform`.

`SynthID.get_pivotal(text)` returns mean-over-depth pivots for GoF. Native `mean` / `weighted_mean` detectors still work; thresholds may need retuning for continuous g-values.

```bash
# Continuous SynthID + GoF (default config; GPU uses bfloat16 by default)
python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 \
  --detector gof --dtype bfloat16

# Please use this for now: Original discrete MarkLLM SynthID: set g_distribution to bernoulli in config
python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --detector native --detect_sample_index 0
```

## Pass@k and shared generations (RQ1 / RQ2)

Quality and detectability share one generation cache under
`outputs/generations/{algorithm}_{dataset}_{model}_n{n_samples}.json`.

Each task entry has **`watermarked` / `unwatermarked` as lists of length
`n_samples`** (independent samples for the same prompt)—not one long
multi-line generation. Inspect `tasks[i].watermarked[j]` for a single
completion.

Generation uses **code-watermark-style stop criteria** (HF
`StoppingCriteria` on `generate`) plus **dataset-specific postprocess**
on the prompt-stripped completion. Detectability scores those truncated
bodies so trailing prompt-repeats do not inflate KGW/SWEET scores.
Re-run with `--force_regenerate` (or delete old generation /
`detect_ckpt` files) if your cache predates this behavior. For an
existing long run, prefer
`python -m scripts.postprocess_generations_cache --input … --inplace`
(keep a backup) then re-score with `--reuse_generations` instead of
regenerating.

### HumanEval: function-body completion, stop words, Pass@k vs detect

HumanEval is **not** “write a whole file.” Each prompt already contains
imports, the function signature, and the docstring (including `>>>`
doctests). The model fills in the **indented body**. Gold solutions look
like `    for idx, elem in enumerate(numbers):` — they do not re-emit
`def has_close_elements(...)`.

Stop truncation (`evaluation/tools/code_completion.py`) cuts the
**completion only** at the earliest **literal** stop string (same idea as
`code-watermark` `HumanEval._stop_at_stop_token`). HumanEval stops:

`\nclass` · `\ndef` · `\n#` · `\n@` · `\nprint` · `\nif` · newline+` ``` ` ·
`<file_sep>` plus extras `\nfrom ` · `\nimport ` · `\npytest.`

The leading newline matters: **column-0** continuations after a newline,
not keywords inside the body.

| In the generated body | Stop fires? |
|---|---|
| `    if x:` / `    # note` / `    def inner():` | No (indented) |
| a new line `def other():` at column 0 | Yes (`\ndef`) |
| a new line `# helper` or `if __name__` at column 0 | Yes |

**Nested helpers are allowed** (`    def helper():` inside the body).
Several official solutions do this (e.g. HumanEval/6, /11, /39). A
*top-level* extra `def` is treated as over-generation and dropped — the
same convention as OpenAI HumanEval / `code-watermark`. After the stop
cut, HumanEval also drops the next column-0 line once an indented body
has started (`truncate_at_dedent`). MBPP uses a different list
(`\nclass`, `\nassert`, `\n"""`, `\nprint`, `\nif`, `\n<|/`) and a regex
split. DS-1000 is left unchanged.

The shared cache stores **prompt-stripped, stop-truncated completions**.
RQ1 and RQ2 then concatenate differently:

| Stage | What is used |
|---|---|
| **Detect (RQ2)** | completion only (MarkLLM `WatermarkedTextDetectionPipeline`; do not score the unwatermarked prompt) |
| **Pass@k (RQ1)** | `prompt + completion + test + check(entry_point)` — same executable unit as `code-watermark` `postprocess_generation` + HF `code_eval` |

`run_quality.py` rebuilds the full program with
`full_program_from_completion` before `code_eval`. Detection never
re-prepends the prompt.

You do **not** need to run `run_generate.py` first. Both
`run_quality.py` and `run_detectability.py` call `generate_or_load`:
on a cache miss (or with `--force_regenerate`) they generate WM/unWM
completions, save them to that path, then continue. Optional standalone
generation:

```bash
python -m experiments.run_generate \
  --algorithm KGW --dataset humaneval --model bigcode/starcoder2-7b \
  --n_samples 20 --max_samples 20 --temperature 0.2 --seed 42
```

`--prompt_mode` (default `completion`) is how the dataset prompt is fed to generate. `completion` is the raw task prefix (StarCoder-style fill-in). `instruct` wraps that prefix with the tokenizer chat template (user turn, `add_generation_prompt=True`) for chat/instruct models such as Qwen2.5-Coder-Instruct. Completions are still prompt-stripped for detect and Pass@k; the cache keeps the original dataset prompt. Instruct caches use an `_instruct` suffix so they do not overwrite completion runs.

**Quality — unbiased Pass@k** (Chen et al. Fig. 3 via HF `code_eval`; HumanEval / MBPP):

```bash
export HF_ALLOW_CODE_EVAL=1
python -m experiments.run_quality \
  --algorithm KGW --dataset humaneval --max_samples 10 --n_samples 2 --pass_k 1 2 \
  --reuse_generations
```

**Detectability** (generate-on-miss / reuse the same cache; scores
prompt-stripped, stop-truncated completions only — not `prompt + body`):

```bash
# Generates and saves outputs/generations/... if missing, then detects
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --max_samples 20 --detector native

# Force overwrite the generation cache, then detect
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --force_regenerate

# With n_samples > 1, score every sample by default. To score only the
# i-th sample per prompt (0-based), use --detect_sample_index:
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --detect_sample_index 0
```

**Prefer `run_detectability_ckpt` for large runs.** When you have many
prompts and/or `n_samples` (e.g. full HumanEval × several generations,
slow methods like EXPEdit/ITSEdit), use the checkpointed runner instead
of plain `run_detectability`. It uses the **same** generation and
detection logic (TruncateTask completions, completion-only detect,
`resolve_reverse`, optional GoF), but appends each finished
`(kind, task, sample)` unit to a JSONL file under `outputs/detect_ckpt/`
with `fsync`, so a crash or interrupt loses at most the in-flight unit.
When the run finishes (or on a successful resume), it also writes the
shared `outputs/generations/` JSON for quality / reuse.

```bash
# Recommended for large or long-running RQ2 jobs
python -m experiments.run_detectability_ckpt \
  --algorithm KGW --dataset humaneval \
  --max_samples 20 --n_samples 2 --detector native

# Resume after interrupt / crash: re-run the *same* command (same
# algorithm, dataset, model, n_samples, max_samples). Completed units
# in outputs/detect_ckpt/...jsonl are skipped automatically.
# Do *not* pass --force_regenerate unless you want to wipe the checkpoint.
python -m experiments.run_detectability_ckpt \
  --algorithm KGW --dataset humaneval \
  --max_samples 20 --n_samples 2 --detector native
```

Use plain `run_detectability` for small smoke checks or when a full
generation cache already exists and you only need a quick re-score.

### Score polarity (p-value detectors)

Native detectors return their usual `score` field (no `-log(p)` transform):

- **KGW / SWEET / SynthID / PF** — higher score ⇒ more watermarked.
- **Unbiased / EXPEdit / ITSEdit** — score is a **p-value**; lower ⇒ more watermarked.

`run_detectability.py` keeps those raw scores and passes
`reverse=True` into `DynamicThresholdSuccessRateCalculator` via
`resolve_reverse(...)` when `--reverse auto` (default) and the algorithm
is in `{Unbiased, EXPEdit, ITSEdit}`. That orients TPR / F1 / FPR / ACC
(and any ranking / AUROC-style evaluation that respects `reverse`) so
lower p-values count as the positive class — without converting scores
to `-log(p_value)`. Override with `--reverse true` / `--reverse false`
if needed. The JSON field `lower_score_is_watermarked` records the choice.

`--threshold_mode` chooses how TPR/FPR are computed:

- `dynamic` (default): sklearn ROC (`get_roc_auc` / `get_tpr`, same
  convention as `code-watermark` `src/utils.py`). `--rule best` maximizes
  in-sample F1; `--rule target_fpr` reports TPR at FPR ≤ `--target_fpr`
  (default `0.01`).
- `fixed`: `FundamentalSuccessRateCalculator` at `--fixed_threshold`, or
  the algorithm config cut (SynthID `threshold`, KGW/SWEET `z_threshold`,
  Unbiased/EXPEdit/ITSEdit `p_threshold`).

Short texts that cannot be scored are **not** given a dummy 0.5 / z=0 /
p=1. Each detector returns `invalid=True` / `score=None` when its window
is empty:

- SynthID: token length `<= ngram_len` (default 5)
- KGW / SWEET / Unbiased: `<= prefix_length` (1 / 1 / 5); SWEET also skips
  when entropy filtering leaves no tokens
- PF: `<= ngram` (default 8) — previously scored as 0
- EXPEdit / ITSEdit: empty encoding only (no n-gram window)

RQ2 skips those pairs and records `n_considered`, `n_scored`, `n_skipped`
(split by WM / unWM) in the JSON. HumanEval stop truncation often leaves
very short bodies, so a non-trivial skip rate is expected, not a crash.

```bash
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations --rule target_fpr --target_fpr 0.05

python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations --threshold_mode fixed

python -m experiments.run_detectability \
  --algorithm Unbiased --dataset humaneval --attack none \
  --n_samples 2 --max_samples 10 --detect_sample_index 0 \
  --reuse_generations --rule target_fpr --target_fpr 0.1
```

### Running EXPEdit, ITSEdit, and PF

Same RQ runners as other algorithms; build Cython for the edit methods first (see Install).

```bash
# EXP-Edit (p-value + reverse=True; config/EXPEdit.json)
# No separate run_generate needed — detectability saves the cache.
python -m experiments.run_detectability \
  --algorithm EXPEdit --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --detector native

# ITS-Edit (same polarity convention; config/ITSEdit.json)
python -m experiments.run_detectability \
  --algorithm ITSEdit --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --detector native

# Permute-and-Flip (higher-is-WM score already; config/PF.json)
python -m experiments.run_detectability \
  --algorithm PF --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --detector native
```

Defaults: `--n_samples 20`, `--pass_k 1 10`, `--temperature 0.2`, `--reuse_generations`, `--target_fpr 0.01`. Use `--force_regenerate` to overwrite the cache. `PassOrNotJudger` remains available via `--pass1_judger` for a single-sample smoke check.

## Datasets and judging

Prompts and references follow [code-watermark](../code-watermark) `lm_eval` tasks, while keeping MarkLLM-style `{task, test, entry_point}` dicts.

| Loader | Local path | Prompt style | Official Pass@k | `eval_mode` |
|---|---|---|---|---|
| `HumanEvalDataset` | `dataset/human_eval/test.jsonl` | Full prompt incl. `>>>` doctests | `code_eval` | `humaneval_check` |
| `MBPPDataset` | `dataset/mbpp/` | 3-shot InCoder (default) | `code_eval` | `mbpp_asserts` |
| `DS1000Dataset` | `dataset/ds1000/` | Completion `prompt` | stub | `ds1000_harness` |
| `HumanEvalPackDataset` | `dataset/humanevalpack/` | Instruct gen / bare judge task | stub | `humanevalpack` |

## Experiments

Run from `evaluate-code-watermark/`.

Shared flags include: `--algorithm`, `--dataset`, `--model`, `--dtype` (default `bfloat16`), `--prompt_mode {completion,instruct}` (default `completion`), `--n_samples`, `--pass_k`, `--temperature`, `--seed`, `--reuse_generations` / `--force_regenerate`, `--generations_path`, `--detect_sample_index` (RQ2: score the `i`-th sample per prompt when `n_samples > 1`), `--from_huggingface`, `--mbpp_zero_shot`, … Device/dtype are independent of `--detector native` vs `gof`.

```bash
# RQ3 — length / entropy vs detection
python -m experiments.run_mechanism --algorithm KGW --dataset humaneval --max_samples 5

# RQ4 — wall-clock practicality
python -m experiments.run_practicality --algorithm KGW --dataset humaneval --max_samples 3

# RQ2 — GoF on continuous SynthID
python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --detector gof --gof_test kuiper --gof_alpha 0.01
```

Outputs: `outputs/generations/`, `outputs/quality/`, `outputs/detectability/{clean,robustness}/`, `outputs/detect_ckpt/` (JSONL from `run_detectability_ckpt`), `outputs/mechanism/`, `outputs/practicality/`.

**RQ map:** RQ1 quality (Pass@k) · RQ2 detectability (+ robustness / GoF) · RQ3 mechanism · RQ4 practicality.

## Smoke tests

```bash
python -m unittest \
  test.test_pass_at_k test.test_dataset_contracts \
  test.test_code_completion test.test_synthid_sum_probs \
  test.test_synthid_short_sequence test.test_detect_short_sequence \
  test.test_detectability_metrics -v
```

## Layout

- `watermark/` — seven algorithms + `AutoWatermark` / `AutoConfig`
- `detection/gof/` — GoF `detect_utils`, Irwin–Hall PIT, `GoFDetector` adapter
- `evaluation/` — datasets, pipelines, `pass_at_k`, `code_completion`, editors/analyzers
- `experiments/` — `generation_cache.py`, `run_generate.py`, RQ runners
- `scripts/` — offline cache postprocess (`postprocess_generations_cache`)
- `visualize/`, `font/` — MarkLLM visualization assets
- `config/` — per-algorithm JSON configs
- `dataset/` — HumanEval + placeholders for other benchmarks

## Changes since `648a1d9` (Update json naming in detectability.clean path)

Stop-truncated shared cache, ROC-style TPR@FPR, fixed-threshold mode, and
skip-not-score for short SynthID completions. Do **not** commit
`outputs/`, downloaded MBPP JSONL, or rebuilt Cython `levenshtein.c`.

### Added

| File | Role |
|---|---|
| `evaluation/tools/code_completion.py` | HumanEval/MBPP stop lists, `stop_at_stop_token` / `first_block`, `truncate_at_dedent`, HF `EndOfFunctionCriteria`, `watermark_code_stopping`, `format_generation_prompt` |
| `scripts/postprocess_generations_cache.py` | Offline stop-truncate an existing `outputs/generations/` JSON (avoid regenerating) |
| `scripts/__init__.py` | Package marker so `python -m scripts.postprocess_generations_cache` works |
| `test/test_code_completion.py` | Stop-cut / nested-`if` / column-0 helper tests |
| `test/test_detect_short_sequence.py` | Skip contract for KGW/SWEET/Unbiased/PF/EXPEdit/ITSEdit when too short |

### Edited

| File | What changed |
|---|---|
| `experiments/common.py` | `--prompt_mode {completion,instruct}`; `trust_remote_code=True` on model/tokenizer load |
| `experiments/generation_cache.py` | `StoppingCriteria` during generate; TruncateTask + stop-truncated cache; `--prompt_mode` wrap / instruct filename suffix |
| `experiments/run_detectability.py` | `--threshold_mode {dynamic,fixed}`; ROC TPR@FPR; skip `invalid`; detect JSON names include model slug |
| `experiments/run_detectability_ckpt.py` | Same detect / skip / threshold logic as the non-ckpt runner |
| `experiments/run_quality.py` | Stop-truncate (idempotent) instead of `CodeGenerationTextEditor`; still `prompt + completion` for `code_eval` |
| `evaluation/tools/success_rate_calculator.py` | `get_roc_auc` / `get_tpr` / `find_code_start`; `FundamentalSuccessRateCalculator` score+threshold cuts; dynamic `target_fpr` uses ROC TPR |
| `watermark/synthid/synthid.py` | Length `<= ngram_len` → `invalid` / `score=None` (not 0.5); empty `unfold`; bfloat16 `.float()` before numpy |
| `watermark/kgw/kgw.py`, `sweet/sweet.py`, `unbiased/unbiased.py`, `pf/pf.py`, `exp_edit/exp_edit.py`, `its_edit/its_edit.py` | Same `unscored_detection` skip in `detect_watermark` (prefix/n-gram/empty) |
| `watermark/base.py` | Shared `unscored_detection` / `min_detect_context_len` |
| `detection/gof/adapter.py`, `detection/gof/wrapper.py` | Skip / `invalid` for empty or short SynthID pivots |
| `evaluation/dataset.py` | MBPP few-shot: read problem text from `text` **or** HF `prompt` |
| `test/test_detectability_metrics.py`, `test/test_dataset_contracts.py` | ROC TPR@FPR, skip counts, MBPP prompt-field contract |
| `README.md` | This section, Pass@k vs detect, stop-word semantics, `--threshold_mode` |

## Status

Pass@k + shared generations are wired for HumanEval/MBPP. `run_detectability` / `run_quality` generate-on-miss into `outputs/generations/`. P-value detectors use `resolve_reverse` (not `-log(p)`). Short SynthID gens are skipped, not scored 0.5. DS-1000 harness, HumanEvalPack OctoPack, and EXPEdit/ITSEdit GoF pivots are follow-ups.
