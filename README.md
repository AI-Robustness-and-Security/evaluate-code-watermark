# Evaluate Code Watermark

Scaffold for evaluating text watermarks on **code generation**, adapted from [MarkLLM](https://github.com/THU-BPM/MarkLLM). The goal is to measure how well watermarking methods preserve functional correctness (Pass@k), remain detectable (including under edits), behave under code-specific conditions, and stay practical. The focus is on distortion-free watermarks for code.

Dataset field packing is checked against [code-watermark](https://github.com/TimeLovercc/code-watermark) `lm_eval` task APIs. GoF detection follows [GoF-for-Watermark-Detection](https://github.com/hwq0726/GoF-for-Watermark-Detection) (He et al., NeurIPS 2025).

## Algorithms

| Algorithm name | Load key | Package / config |
|---|---|---|
| SynthID-Text | `SynthID` | `watermark/synthid/`, `config/SynthID.json` |
| Unbiased (δ) | `Unbiased` | `watermark/unbiased/`, `config/Unbiased.json` (`"type": "delta"`) |
| EXP-Edit | `EXPEdit` | `watermark/exp_edit/` |
| ITS-Edit | `ITSEdit` | `watermark/its_edit/` |
| Permute-and-Flip | `PF` | `watermark/pf/` |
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

**EXPEdit / ITSEdit:** build Cython extensions under those packages if imports fail.

**GoF:** needs `numpy` and `scipy` (listed in `requirements.txt`).

## SynthID: continuous vs discrete g-values

Default config uses **continuous** SynthID (`"g_distribution": "uniform"`) so g-values are U[0,1] per tournament layer, matching the GoF paper. Set `"g_distribution": "bernoulli"` for MarkLLM-style discrete Bernoulli(0.5) g-values.

`SynthID.get_pivotal(text)` returns mean-over-depth pivots for GoF. Native `mean` / `weighted_mean` detectors still work; thresholds may need retuning for continuous g-values.

## Datasets and Pass@k judging

| Loader | Local path | `eval_mode` | Judging |
|---|---|---|---|
| `HumanEvalDataset` | `dataset/human_eval/test.jsonl` (bundled) | `humaneval_check` | `test` + `check(entry_point)` |
| `MBPPDataset` | `dataset/mbpp/mbpp.jsonl` | `mbpp_asserts` | assert lines only (no `check`) |
| `DS1000Dataset` | `dataset/ds1000/ds1000.jsonl` | `ds1000_harness` | stub — needs official harness |
| `HumanEvalPackDataset` | `dataset/humanevalpack/humanevalpack.jsonl` | `humanevalpack` | skip double-`check` if present |

Use `--from_huggingface` on experiment scripts to download once via `datasets` when local JSONL is missing. Contract helpers live in `evaluation/tools/dataset_contract_check.py` (golden strings mirror code-watermark `get_reference`).

## Experiments (RQ stubs)

Run from `evaluate-code-watermark/` (scripts `chdir` to the project root).

Shared flags: `--algorithm`, `--dataset`, `--model`, `--device`, `--max_samples`, `--output_dir`, `--from_huggingface`, plus `--language` / `--library` where relevant.

```bash
# RQ1 — Pass@k (quality)
python -m experiments.run_quality --algorithm KGW --dataset humaneval --max_samples 5

# RQ2 — clean detectability (native detector)
python -m experiments.run_detectability --algorithm KGW --dataset humaneval --attack none --max_samples 5

# RQ2 — robustness under edits
python -m experiments.run_detectability --algorithm KGW --dataset humaneval --attack word_deletion --max_samples 5

# RQ2 — GoF detector on continuous SynthID
python -m experiments.run_detectability \
  --algorithm SynthID --dataset humaneval --attack none \
  --detector gof --gof_test kuiper --gof_alpha 0.01 --max_samples 5

# RQ3 — length / entropy vs detection
python -m experiments.run_mechanism --algorithm KGW --dataset humaneval --max_samples 5

# RQ4 — wall-clock practicality
python -m experiments.run_practicality --algorithm KGW --dataset humaneval --max_samples 3
```

GoF CLI: `--detector native|gof`, `--gof_test` (e.g. `kuiper`, `phi_divergence`, `sum_based`), `--gof_alpha` (default `0.01`). GoF is wired for **SynthID** only in this pass; EXPEdit/ITSEdit need pivot export (stubs raise `NotImplementedError`).

Outputs: `outputs/quality/`, `outputs/detectability/{clean,robustness}/`, `outputs/mechanism/`, `outputs/practicality/`.

**RQ map:** RQ1 quality · RQ2 detectability (+ robustness via `--attack`, GoF via `--detector`) · RQ3 mechanism · RQ4 practicality.

## Smoke tests

```bash
python -m unittest test.test_dataset_contracts -v
```

## Layout

- `watermark/` — seven algorithms + `AutoWatermark` / `AutoConfig`
- `detection/gof/` — GoF `detect_utils`, Irwin–Hall PIT, `GoFDetector` adapter
- `evaluation/` — datasets, pipelines, editors/analyzers, contract checks
- `experiments/` — RQ entrypoints (`common.py`, `run_*.py`)
- `visualize/`, `font/` — MarkLLM visualization assets
- `config/` — per-algorithm JSON configs
- `dataset/` — HumanEval + placeholders for other benchmarks

## Status

Runnable stubs for the paper pipeline. Full sweeps, DS-1000 harness grading, multi-language HumanEvalPack sandboxes, and EXPEdit/ITSEdit GoF pivots are follow-ups.
