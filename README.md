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

**Quality — unbiased Pass@k** (Chen et al. Fig. 3 via HF `code_eval`; HumanEval / MBPP):

```bash
export HF_ALLOW_CODE_EVAL=1
python -m experiments.run_quality \
  --algorithm KGW --dataset humaneval --max_samples 10 --n_samples 2 --pass_k 1 2 \
  --reuse_generations
```

**Detectability** (generate-on-miss / reuse the same cache; scores
prompt-stripped completions only, matching MarkLLM’s detection pipeline):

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

`--rule` selects the dynamic threshold rule (`best` or `target_fpr`);
with `target_fpr`, set the operating false-positive rate via `--target_fpr`
(default `0.01`):

```bash
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations --rule target_fpr --target_fpr 0.05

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

Shared flags include: `--algorithm`, `--dataset`, `--model`, `--dtype` (default `bfloat16`), `--n_samples`, `--pass_k`, `--temperature`, `--seed`, `--reuse_generations` / `--force_regenerate`, `--generations_path`, `--detect_sample_index` (RQ2: score the `i`-th sample per prompt when `n_samples > 1`), `--from_huggingface`, `--mbpp_zero_shot`, … Device/dtype are independent of `--detector native` vs `gof`.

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
  test.test_synthid_sum_probs test.test_detectability_metrics -v
```

## Layout

- `watermark/` — seven algorithms + `AutoWatermark` / `AutoConfig`
- `detection/gof/` — GoF `detect_utils`, Irwin–Hall PIT, `GoFDetector` adapter
- `evaluation/` — datasets, pipelines, `pass_at_k`, editors/analyzers
- `experiments/` — `generation_cache.py`, `run_generate.py`, RQ runners
- `visualize/`, `font/` — MarkLLM visualization assets
- `config/` — per-algorithm JSON configs
- `dataset/` — HumanEval + placeholders for other benchmarks

## Status

Pass@k + shared generations are wired for HumanEval/MBPP. `run_detectability` / `run_quality` generate-on-miss into `outputs/generations/`. P-value detectors use `resolve_reverse` (not `-log(p)`). DS-1000 harness, HumanEvalPack OctoPack, and EXPEdit/ITSEdit GoF pivots are follow-ups.
