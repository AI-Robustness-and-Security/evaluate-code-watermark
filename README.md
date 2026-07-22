# Evaluate Code Watermark

Scaffold for evaluating text watermarks on **code generation**, adapted from [MarkLLM](https://github.com/THU-BPM/MarkLLM). The goal is to measure how well watermarking methods preserve functional correctness (Pass@k), remain detectable (including under edits), behave under code-specific conditions, and stay practical. The focus will be on Distortion-free watermarks and how they behave on code watermarking.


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

**EXPEdit / ITSEdit:** these methods rely on Cython extensions under their packages. After installing requirements (includes `Cython`), build the extensions from each algorithm directory if imports fail (see MarkLLM docs / package `setup` or `*.pyx` build steps).

## Datasets

| Loader | Local path | Source |
|---|---|---|
| `HumanEvalDataset` | `dataset/human_eval/test.jsonl` (**bundled**) | OpenAI HumanEval |
| `MBPPDataset` | `dataset/mbpp/mbpp.jsonl` | HuggingFace `google-research-datasets/mbpp` (sanitized) |
| `DS1000Dataset` | `dataset/ds1000/ds1000.jsonl` | HuggingFace `xlangai/DS-1000` |
| `HumanEvalPackDataset` | `dataset/humanevalpack/humanevalpack.jsonl` | HuggingFace `bigcode/humanevalpack` |

`dataset/c4/` is kept for MarkLLM-style smoke tests. Place downloaded JSON/JSONL into the placeholder dirs (`dataset/mbpp/`, `dataset/ds1000/`, `dataset/humanevalpack/`); loaders raise a clear `FileNotFoundError` until data is present. They do **not** auto-download corpora.

Example export with `datasets`:

```python
from datasets import load_dataset
# MBPP sanitized → write JSONL under dataset/mbpp/mbpp.jsonl
# DS-1000 → dataset/ds1000/ds1000.jsonl
# HumanEvalPack → dataset/humanevalpack/humanevalpack.jsonl
```

## Experiments (RQ stubs)

Run from `evaluate-code-watermark/` (scripts `chdir` to the project root).

Shared flags: `--algorithm`, `--dataset` (`humaneval`|`mbpp`|`ds1000`|`humanevalpack`), `--model`, `--device`, `--max_samples`, `--output_dir`, plus `--language` / `--library` where relevant.

```bash
# RQ1 — Pass@k (quality)
python -m experiments.run_quality --algorithm KGW --dataset humaneval --max_samples 5

# RQ2 — clean detectability
python -m experiments.run_detectability --algorithm KGW --dataset humaneval --attack none --max_samples 5

# RQ2 — robustness under edits
python -m experiments.run_detectability --algorithm KGW --dataset humaneval --attack word_deletion --max_samples 5

# RQ3 — length / entropy vs detection
python -m experiments.run_mechanism --algorithm KGW --dataset humaneval --max_samples 5

# RQ4 — wall-clock practicality (+ deployment checklist)
# We may not need this experiments. We could present a table
# that contains whether this algorithm reqires training or
# take extra detection time.
python -m experiments.run_practicality --algorithm KGW --dataset humaneval --max_samples 3

# or time all kept algorithms.
# Same comments as above.
python -m experiments.run_practicality --all_algorithms --dataset humaneval --max_samples 3
```

Outputs land under `outputs/quality/`, `outputs/detectability/{clean,robustness}/`, `outputs/mechanism/`, and `outputs/practicality/`.

**RQ map:** RQ1 quality · RQ2 detectability (+ robustness via `--attack`) · RQ3 mechanism · RQ4 practicality.

## Layout

- `watermark/` — seven algorithms + `AutoWatermark` / `AutoConfig`
- `evaluation/` — datasets, detection & quality pipelines, editors/analyzers
- `experiments/` — RQ entrypoints (`common.py`, `run_*.py`)
- `visualize/`, `font/` — MarkLLM visualization assets
- `config/` — per-algorithm JSON configs
- `dataset/` — HumanEval + placeholders for other benchmarks

## Status

End-to-end pipelines (large sweeps, GoF detectors, full HF corpus ingestion) are still WIP—these scripts are runnable stubs, not production benchmark runners.
