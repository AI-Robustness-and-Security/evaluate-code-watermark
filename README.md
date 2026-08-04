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

**EXPEdit / ITSEdit:** build Cython extensions once if `levenshtein` import fails:

```bash
cd watermark/exp_edit/cython_files && python setup.py build_ext --inplace && cd -
cd watermark/its_edit/cython_files && python setup.py build_ext --inplace && cd -
```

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

# Original discrete MarkLLM SynthID: set g_distribution to bernoulli in config
python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --detector native --config_path config/SynthID.json
```

## Pass@k and shared generations (RQ1 / RQ2)

Quality and detectability share one generation cache so watermarked / unwatermarked samples are not regenerated.

1. **Generate** (or let quality/detectability generate-on-miss):
```bash
python -m experiments.run_generate \
  --algorithm KGW --dataset humaneval --model bigcode/starcoder2-7b \
  --n_samples 20 --max_samples 20 --temperature 0.2 --seed 42
```
Cache path: `outputs/generations/{algorithm}_{dataset}_{model}_n{n_samples}.json`

2. **Quality — unbiased Pass@k** (Chen et al. Fig. 3 via HF `code_eval`; HumanEval / MBPP):
```bash
export HF_ALLOW_CODE_EVAL=1
python -m experiments.run_quality \
  --algorithm KGW --dataset humaneval --n_samples 20 --pass_k 1 10 \
  --reuse_generations
```

3. **Detectability** (reuses the same cache):
```bash
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations
# Score only sample 0 per task (faster):
python -m experiments.run_detectability ... --detect_sample_index 0
```

RQ2 scores are always **higher-is-watermarked**. P-value detectors (**Unbiased**, **EXPEdit**, **ITSEdit**) return `score = -log(p_value)` plus raw `p_value`; KGW / SWEET / SynthID / PF already use higher-is-WM statistics. Metrics in the JSON include:

- **`auroc`** — threshold-free ranking quality
- **`at_target_fpr`** — TPR / FPR / F1 at empirical FPR ≤ `--target_fpr` (default **0.01**; primary dynamic cut)
- **`at_fixed_threshold`** — native config decision (`z_threshold` / `threshold` / `p_threshold`)
- **`at_best_f1`** — in-sample F1-maximizing oracle (**reference only**; can look optimistic / weird on tiny N)

Default `--rule target_fpr` labels `metrics.primary` as the target-FPR block; use `--rule best` only if you want the oracle cut as primary.

Change the operating FPR with `--target_fpr` (e.g. 5% or 10% instead of 1%):

```bash
python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations --target_fpr 0.05

python -m experiments.run_detectability \
  --algorithm Unbiased --dataset humaneval --attack none \
  --reuse_generations --target_fpr 0.1
```

### Running EXPEdit, ITSEdit, and PF

Same RQ runners as other algorithms; build Cython for the edit methods first (see Install).

```bash
# EXP-Edit (p-value detector → score=-log(p); config/EXPEdit.json)
python -m experiments.run_generate \
  --algorithm EXPEdit --dataset humaneval --n_samples 2 --max_samples 5
python -m experiments.run_detectability \
  --algorithm EXPEdit --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --reuse_generations --detector native

# ITS-Edit (same polarity convention; config/ITSEdit.json)
python -m experiments.run_detectability \
  --algorithm ITSEdit --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --reuse_generations --detector native

# Permute-and-Flip (higher-is-WM score already; config/PF.json)
python -m experiments.run_detectability \
  --algorithm PF --dataset humaneval --attack none \
  --n_samples 2 --max_samples 5 --reuse_generations --detector native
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

Shared flags include: `--algorithm`, `--dataset`, `--model`, `--dtype` (default `bfloat16`), `--n_samples`, `--pass_k`, `--temperature`, `--seed`, `--reuse_generations` / `--force_regenerate`, `--generations_path`, `--from_huggingface`, `--mbpp_zero_shot`, … Device/dtype are independent of `--detector native` vs `gof`.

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

Outputs: `outputs/generations/`, `outputs/quality/`, `outputs/detectability/{clean,robustness}/`, `outputs/mechanism/`, `outputs/practicality/`.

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

Pass@k + shared generations are wired for HumanEval/MBPP. DS-1000 harness, HumanEvalPack OctoPack, and EXPEdit/ITSEdit GoF pivots are follow-ups.
