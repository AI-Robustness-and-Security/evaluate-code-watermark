# Evaluate Code Watermark

Evaluate **distortion-free** text watermarks on **code generation**, adapted from [MarkLLM](https://github.com/THU-BPM/MarkLLM). Dataset packing follows [code-watermark](https://github.com/TimeLovercc/code-watermark). GoF detection follows [GoF-for-Watermark-Detection](https://github.com/hwq0726/GoF-for-Watermark-Detection) (He et al., NeurIPS 2025).

## Paper

This repository accompanies the paper **"MarkMyCode: Evaluating Distortion-Free Watermarks for Code Generation"** (currently under review). A citation will be added here once it is published.

## Research questions
| RQ | Focus | Main runners |
|---|---|---|
| **RQ1** Quality and detectability | Pass@k vs unwatermarked and vs KGW/SWEET; AUROC / TPR under clean and semantics-preserving edits | `run_quality`, `run_detectability` (+ GoF) |
| **RQ2** Mechanism | Low entropy and short outputs | temperature ablations, `compute_sample_entropy.py`, `analyze_gof_power.py` |
| **RQ3** Practicality | No extra training / language-specific structure; speculative decoding | `run_speculative.sh` |

Draft length in the paper is \(k\) (tokens per target call). The CLI still uses `--gamma` / `GAMMA` so it is not confused with KGW’s vocabulary-split \(\gamma\).

## Algorithms

| Name | Load key | Config notes |
|---|---|---|
| SynthID-Text | `SynthID` | bernoulli, `top_k=40`; generate with `--top_p 1.0` |
| Unbiased (δ) | `Unbiased` | `"type": "delta"`, `ignore_history=0` |
| EXP-Edit | `EXPEdit` | `pseudo_length=100`, `n_runs=50` |
| KGW / WLLM | `KGW` | green-list baseline |
| Sweet | `SWEET` | entropy-gated KGW |

```python
from watermark.auto_watermark import AutoWatermark

my_watermark = AutoWatermark.load(
    "KGW",
    algorithm_config="config/KGW.json",
    transformers_config=transformers_config,
)
```

## Install

```bash
pip install -r requirements.txt
```

Tested stack: `transformers==4.57.1`, `datasets==4.4.1`, `huggingface-hub==0.36.0` (unpinned in `requirements.txt`).

**EXPEdit Cython** (if `levenshtein` import fails):

```bash
cd watermark/exp_edit/cython_files
# If needed, point cythonize(...) at the local 'levenshtein.pyx', then:
python3 setup.py build_ext --inplace
cd -
```

**HumanEvalPack Pass@k** needs host toolchains (detection does not):

```bash
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev default-jdk nodejs
```

| Language | Packages |
|---|---|
| C++ | `g++` + `libssl-dev` (OctoPack links `-lcrypto -lssl`) |
| Java | `default-jdk` |
| JavaScript | `nodejs` |

C++ Pass@k uses a sandboxed runner (`evaluation/tools/cpp_exec.py`) instead of OctoPack’s unbounded `unsafe_execute_cpp`. Java/JS use upstream OctoPack.

## Paper defaults

| Knob | Default |
|---|---|
| Models | `bigcode/starcoder2-7b`, `infly/OpenCoder-1.5B-Instruct`, `Qwen/Qwen2.5-Coder-7B` |
| Datasets | HumanEval, MBPP, DS-1000 (`numpy`), HumanEvalPack (`cpp`/`java`/`js`) |
| Samples | `--n_samples 20`, `--max_new_tokens 200`, `--seed 42`, `--dtype bfloat16` |
| Temperature | `0.2`, `0.6`, `1.0` (non-default T → `_T0.6` / `_T1` cache suffixes) |
| Nucleus | `--top_p 0.95` (SynthID: `--top_p 1.0`) |
| Detect | `--detect_sample_index 0`, `--rule target_fpr --target_fpr 0.01` (also `0.05`), `--negatives human` |
| Pass@k | `--pass_k 1 10` with `HF_ALLOW_CODE_EVAL=1` |

**SynthID:** bernoulli + `top_k=40`, no nucleus (`--top_p 1.0`).  
**Unbiased:** `ignore_history_{generation,detection}=0` in `config/Unbiased.json`.  
**SpS (RQ3):** StarCoder2-7B target + 3B draft, \(k{=}4\) (`GAMMA=4`), `T=1.0`, `n_samples=5`, HumanEval + HEP C++. MWS = `DRAFT_WATERMARK=1`; MSE = `MSE=1`.

```bash
DRAFT_WATERMARK=1 GAMMA=4 ALGORITHMS="KGW SynthID Unbiased EXPEdit" \
  bash scripts/run_speculative.sh
MSE=1 GAMMA=4 ALGORITHMS="SynthID Unbiased EXPEdit" \
  bash scripts/run_speculative.sh
```

## Shared generations and Pass@k

Quality and detectability share `outputs/generations/{algorithm}_{dataset}_{model}_n{n_samples}.json` (HEP adds `-{cpp|java|js}`; DS-1000 adds `-{library}`). Each task stores `watermarked` / `unwatermarked` lists of length `n_samples`.

Generation applies code-watermark-style stop criteria plus dataset postprocess. **Detect** scores the stop-truncated completion only; **Pass@k** reassembles stub/prompt + body. Caches are `meta.cache_version` **2** (batched generate, per-sample keys, temp/top_p inside one-hot processors). Rebuild old caches with `bash scripts/regenerate_generations.sh`.

```bash
# Optional standalone generate (quality/detect also generate-on-miss)
python -m experiments.run_generate \
  --algorithm KGW --dataset humaneval --model bigcode/starcoder2-7b \
  --n_samples 20 --max_samples 20 --temperature 0.2 --top_p 0.95 --seed 42

export HF_ALLOW_CODE_EVAL=1
python -m experiments.run_quality \
  --algorithm KGW --dataset humaneval --n_samples 20 --pass_k 1 10 \
  --reuse_generations

# HumanEvalPack (--language required) / DS-1000
python -m experiments.run_quality \
  --algorithm SynthID --dataset humanevalpack --language java \
  --from_huggingface --n_samples 20 --pass_k 1 10
python -m experiments.run_quality \
  --algorithm SynthID --dataset ds1000 --library numpy \
  --from_huggingface --n_samples 20 --pass_k 1 10
```

## Detectability

```bash
# Prefer ckpt runner for large / slow jobs (resume-safe JSONL under outputs/detect_ckpt/)
python -m experiments.run_detectability_ckpt \
  --algorithm EXPEdit --dataset humaneval --detector native \
  --n_samples 20 --detect_sample_index 0 --negatives human

python -m experiments.run_detectability \
  --algorithm KGW --dataset humaneval --attack none \
  --n_samples 20 --reuse_generations --rule target_fpr --target_fpr 0.01
```

**Score polarity:** KGW / SWEET / SynthID — higher ⇒ WM. Unbiased / EXPEdit — **p-value**, lower ⇒ WM (`reverse=True` via `resolve_reverse`). Short / `invalid` completions are **skipped**, never scored with a dummy.

`--threshold_mode dynamic` (default) + `--rule target_fpr` reports TPR at FPR ≤ `--target_fpr`. `--threshold_mode fixed` uses the config cut (`z_threshold` / `threshold` / `p_threshold`).

### Robustness attacks

`--attack` edits completions in memory (caches unchanged). Results under `outputs/detectability/robustness/`.

| `--attack` | Notes | Strength |
|---|---|---|
| `none` | Clean | |
| `whitespace` | Blank lines / spaces around operators (literals & multi-char ops untouched) | `--whitespace_intensity` (0.5) |
| `identifier_rename` | Rename locals (AST on Python) | `--rename_frac` (0.8) |
| `dead_code` | Insert no-ops | `--dead_code_inserts` (2) |

```bash
for attack in whitespace identifier_rename dead_code; do
  for fpr in 0.01 0.05; do
    GENERATIONS_DIR=outputs/attack_T1 \
    ALGORITHMS="KGW SynthID Unbiased EXPEdit" \
    SKIP_EXISTING=0 LOG_DIR=outputs/logs/attack_${attack} \
      bash scripts/run_detectability_from_generations.sh --attack "$attack" --target_fpr "$fpr"
  done
done
```

Use `SKIP_EXISTING=0` for attack batches (skip logic looks for clean detect files).

## Datasets

| Loader | Prompt | Pass@k |
|---|---|---|
| HumanEval | Full prompt + doctests | HF `code_eval` |
| MBPP | 3-shot InCoder (default) | HF `code_eval` |
| DS-1000 | Completion | HKUNLP `problem.test` + Chen |
| HumanEvalPack | Instruct + stub; judge on bare stub | `code_eval_octopack` |

`--from_huggingface` downloads HEP / DS-1000 into `dataset/` (gitignored).

## Batch scripts

```bash
# From existing caches
bash scripts/run_quality_from_generations.sh
ALGORITHMS="KGW SynthID Unbiased EXPEdit" bash scripts/run_detectability_from_generations.sh

# Checkpointed detect batches
bash scripts/run_synthid_ckpt_batch.sh
bash scripts/run_unbiased_ckpt_batch.sh
bash scripts/run_expedit_ckpt_batch.sh

# GoF + entropy / ceiling analysis
python -m experiments.run_gof_detect \
  --algorithm Unbiased --generations_path outputs/generations/Unbiased_humaneval_starcoder2-7b_n20_T1.json \
  --tests fisher hc kuiper --negatives human --output_dir outputs/gof
python scripts/compute_sample_entropy.py \
  --generations_paths outputs/generations/Unbiased_*_n20_T1.json \
  --output_dir outputs/entropy --skip_existing
python scripts/analyze_gof_power.py --negatives human \
  --gof_dir outputs/gof --detect_dir outputs/detectability/clean \
  --entropy_dir outputs/entropy --out_dir outputs/gof/analysis
```

## Paper figures

PDFs under `notebooks/figures/` and root `tables/` / `figures/` are **gitignored**. Regenerate with [`notebooks/paper_main_results.py`](notebooks/paper_main_results.py):

```bash
python3 - <<'PY'
import sys; sys.path.insert(0, "notebooks")
from paper_main_results import (
    FIG_DIR, _model_panels, load_frames, load_gof_summary, load_sps,
    plot_grouped_bars, plot_gof_vs_native, plot_gof_by_temperature,
    plot_gof_frontier, plot_information_ceiling, plot_temperature_lines,
    plot_sps_tradeoff, write_sps_table, write_sps_mws_mse_table,
)
_, _, joined = load_frames(negatives="human")
for panels, name in [
    (_model_panels("humaneval"), "bar_humaneval_vshuman.pdf"),
    (_model_panels("mbpp"), "bar_mbpp_vshuman.pdf"),
    (_model_panels("ds1000", library="numpy"), "bar_ds1000_vshuman.pdf"),
    (_model_panels("humanevalpack", language="cpp"), "bar_hep_cpp_vshuman.pdf"),
    (_model_panels("humanevalpack", language="java"), "bar_hep_java_vshuman.pdf"),
    (_model_panels("humanevalpack", language="js"), "bar_hep_js_vshuman.pdf"),
]:
    plot_grouped_bars(joined, panels, FIG_DIR / name)
gof = load_gof_summary(negatives="human")
plot_gof_vs_native(gof, FIG_DIR / "gof_vs_native_vshuman.pdf")
plot_gof_by_temperature(FIG_DIR / "gof_by_temperature_vshuman.pdf", negatives="human")
plot_gof_frontier(joined, gof, FIG_DIR / "gof_frontier_T1_vshuman.pdf")
plot_temperature_lines(joined, FIG_DIR / "temperature_lines_vshuman.pdf")
plot_information_ceiling(FIG_DIR / "information_ceiling_T1_vshuman.pdf",
                         negatives="human", temperature=1.0)
write_sps_table(load_sps()); write_sps_mws_mse_table()
plot_sps_tradeoff(load_sps(), FIG_DIR / "sps_tradeoff.pdf")
PY
```

## Smoke tests

```bash
python -m unittest \
  test.test_pass_at_k test.test_dataset_contracts \
  test.test_code_completion test.test_synthid_sum_probs \
  test.test_synthid_short_sequence test.test_detect_short_sequence \
  test.test_detectability_metrics -v
```

## Layout

- `watermark/` — algorithms (AutoWatermark)
- `detection/gof/` — GoF pivots / Irwin–Hall PIT
- `evaluation/` — datasets, Pass@k, attacks, C++ sandbox
- `experiments/` — generation cache and RQ runners
- `scripts/` — batch / GoF / SpS / entropy helpers
- `notebooks/paper_main_results.py` — paper figures and tables
- `config/` — per-algorithm JSON
- `dataset/` — local JSONL / downloads (HEP/DS-1000 gitignored)
- `outputs/` — run caches (gitignored)
- `tables/`, `figures/`, `notebooks/figures/` — local paper artifacts (gitignored)
