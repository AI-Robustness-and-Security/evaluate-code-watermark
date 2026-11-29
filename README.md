# Evaluate Code Watermark

Scaffold for evaluating text watermarks on **code generation**, adapted from [MarkLLM](https://github.com/THU-BPM/MarkLLM). The goal is to measure how well watermarking methods preserve functional correctness (Pass@k), remain detectable (including under edits), behave under code-specific conditions, and stay practical. The focus is on distortion-free watermarks for code.

Dataset field packing is checked against [code-watermark](https://github.com/TimeLovercc/code-watermark) `lm_eval` task APIs. GoF detection follows [GoF-for-Watermark-Detection](https://github.com/hwq0726/GoF-for-Watermark-Detection) (He et al., NeurIPS 2025).

## Algorithms

| Algorithm name | Load key | Package / config |
|---|---|---|
| SynthID-Text | `SynthID` | `watermark/synthid/`, `config/SynthID.json` (bernoulli, `top_k=40`; generate with `--top_p 1.0`) |
| Unbiased (δ) | `Unbiased` | `watermark/unbiased/`, `config/Unbiased.json` (`"type": "delta"`, `ignore_history=0`) |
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

**Tested Hugging Face stack** (versions installed in the project venv via `pip`):

| Package | Version |
|---|---|
| `transformers` | 4.57.1 |
| `datasets` | 4.4.1 |
| `huggingface-hub` | 0.36.0 |

`requirements.txt` lists unpinned top-level deps; pin the trio above if you need
reproducibility across machines. `evaluate.load("code_eval")` and OctoPack also
pull in additional packages at runtime.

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

**HumanEvalPack Pass@k (system packages):** RQ1 quality for
`--dataset humanevalpack` uses Hugging Face
`Muennighoff/code_eval_octopack`, which **compiles and runs** solutions on the
host. `pip install` is not enough — install the toolchain inside your
environment (Docker image, VM, or host) before running `run_quality`:

| Language | `--language` | Required packages (Debian/Ubuntu) | Used by |
|---|---|---|---|
| C++ | `cpp` | `g++` (`build-essential`) **and** `libssl-dev` | OctoPack runs `g++ … -lcrypto -lssl`; without OpenSSL dev libs every C++ job fails to link and Pass@k stays **0** even when plain `g++` works |
| Java | `java` | `default-jdk` (`javac` + `java` on `PATH`) | OctoPack compiles `Main.java` and runs `java Main` |
| JavaScript | `js` | `nodejs` (`node` on `PATH`) | OctoPack runs `node test.js` |

```bash
# Debian / Ubuntu (run inside the container or VM where you evaluate)
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev default-jdk nodejs

# Quick sanity check
g++ --version && javac -version && java -version && node --version
```

HumanEval / MBPP Pass@k use Python `code_eval` only (no `g++`/`javac`/`node`).
DS-1000 uses HKUNLP `problem.test` (Python subprocess). These HumanEvalPack
deps are **not** required for RQ2 detectability (detection scores completion
text only).

**Note:** Our OctoPack C++ prep (`evaluation/tools/humanevalpack_eval.py`) does
**not** include `boost/any.hpp` (Boost is optional and often missing in minimal
images). The OpenSSL linker flags come from upstream OctoPack itself.

### C++ runs in a sandbox (`evaluation/tools/cpp_exec.py`)

C++ Pass@k does **not** use OctoPack's `unsafe_execute_cpp`. That function runs
model-generated binaries with no resource limits and, on timeout, kills only its
Python wrapper — the compiled binary is a grandchild process, so it survives as
an orphan. Generated C++ frequently contains unsigned underflow in loop bounds
(`for (i = 0; i < v.size() - 2; i++)` on a short vector) or plain infinite
loops, so those orphans accumulate and can exhaust host RAM and CPU. A full
`humanevalpack-cpp` run compiles and executes ~6.5k binaries, which is enough to
trigger the OOM killer and take down unrelated desktop applications.

`compute_cpp_pass_at_k` replaces it. Each program is compiled to its own temp
directory and executed in its **own process group** under explicit rlimits, and
the entire group is SIGKILLed on timeout. Paths are absolute, so nothing
`chdir`s the shared interpreter from a worker thread.

| Env var | Default | Limit |
|---|---|---|
| `HEP_CPP_MEMORY_GB` | `2` | Address space (`RLIMIT_AS`) |
| `HEP_CPP_CPU_SECONDS` | `10` | CPU time (`RLIMIT_CPU`) |
| `HEP_CPP_WALL_SECONDS` | `15` | Wall clock before the process group is killed |
| `HEP_CPP_COMPILE_SECONDS` | `60` | `g++` timeout |
| `HEP_CPP_OUTPUT_BYTES` | `1048576` | Captured stdout/stderr (`RLIMIT_FSIZE`) |

Defaults are far above what a correct HumanEvalPack solution needs; they only
bound runaway generations. Limits are applied with `prlimit` when available and
fall back to `resource.setrlimit`. If `g++` cannot link `-lcrypto`/`-lssl` the
runner raises `MissingCppToolchain` instead of silently scoring every program as
failed and reporting Pass@k = 0.

Java and JS still use upstream OctoPack.

## Paper defaults (reproduction)

These are the settings used for the main tables and figures. Model loading
defaults to **`--dtype bfloat16`** on GPU.

| Knob | Default |
|---|---|
| Models | `bigcode/starcoder2-7b`, `infly/OpenCoder-1.5B-Instruct`, `Qwen/Qwen2.5-Coder-7B` |
| Datasets | HumanEval, MBPP, DS-1000 (`numpy`), HumanEvalPack (`cpp`/`java`/`js`) |
| Samples | `--n_samples 20`, `--max_new_tokens 200`, `--seed 42` |
| Temperature grid | `0.2`, `0.6`, `1.0` (non-default T gets `_T0.6` / `_T1` cache suffixes) |
| Nucleus (non-SynthID) | `--top_p 0.95` |
| Prompt mode | `--prompt_mode completion` |
| Detect | `--detect_sample_index 0`, `--rule target_fpr`, `--target_fpr 0.01` (and `0.05`), `--negatives human` for paper vs-human tables |
| Pass@k | `--pass_k 1 10` with `HF_ALLOW_CODE_EVAL=1` |

**SynthID (paper):** [`config/SynthID.json`](config/SynthID.json) is discrete MarkLLM
SynthID (`"g_distribution": "bernoulli"`), tournament restricted to
`"top_k": 40`, with `"per_sample_keys": true`. Generate **without nucleus**:

```bash
python -m experiments.run_generate \
  --algorithm SynthID --dataset humaneval --model bigcode/starcoder2-7b \
  --from_huggingface --n_samples 20 --max_samples 164 \
  --temperature 1.0 --top_p 1.0 --dtype bfloat16
```

Native detection uses the mean g-value detector. Continuous/`uniform` g-values
remain available for GoF experiments but are **not** the paper default.

**Unbiased (paper):** [`config/Unbiased.json`](config/Unbiased.json) uses delta
reweighting with **`ignore_history_generation=0`** and
**`ignore_history_detection=0`** (skip reweighting / LLR on repeated contexts).
No extra `--config_path` is required.

**EXP-Edit:** `pseudo_length=100`, native detection with `n_runs=50` (see
`config/EXPEdit.json`).

**SpS (RQ4):** StarCoder2-7B target + StarCoder2-3B draft, `γ=4`, `T=1.0`,
`n_samples=5`, HumanEval + HumanEvalPack C++. MWS = `--draft_watermark`;
MSE = `--mse` (distortion-free methods only).

```bash
# Maintain watermark strength (MWS)
DRAFT_WATERMARK=1 ALGORITHMS="KGW SynthID Unbiased EXPEdit" \
  bash scripts/run_speculative.sh

# Maintain sampling efficiency (MSE; no KGW)
MSE=1 ALGORITHMS="SynthID Unbiased EXPEdit" \
  bash scripts/run_speculative.sh
```

## Pass@k and shared generations (RQ1 / RQ2)

Quality and detectability share one generation cache under
`outputs/generations/{algorithm}_{dataset}_{model}_n{n_samples}.json`.
HumanEvalPack adds `-{cpp|java|js}` after the dataset name; DS-1000 adds
`-{library}` when `--library` is set (omit it for all seven libraries).
Instruct chat-template runs add `_instruct` before `.json`. Detect JSON
and `detect_ckpt/` files use the same slugs.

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
split. DS-1000 stops at `</code>` / `# SOLUTION END` after dropping `BEGIN SOLUTION` markers. HumanEvalPack C++/Java/JS use brace-based `remove_last_block` (no Python `\ndef` stops). Java also strips `public static void main` / `public class Main` (demo harness; gold is method body + class closer only).

The shared cache stores **prompt-stripped, stop-truncated completions**.
RQ1 and RQ2 then concatenate differently (`assemble_program` in
`evaluation/tools/pass_at_k.py`):

| Stage | What is used |
|---|---|
| **Detect (RQ2)** | completion only (do not re-prepend the dataset prompt, instruct wrap, or chat template) |
| **Pass@k HumanEval / MBPP** | `task + completion` (+ test / `check(entry_point)` via HF `code_eval`) |
| **Pass@k HumanEvalPack** | bare code stub (`reference["task"]`) + completion, then OctoPack (not the NL instruct string in `cache["prompt"]`) |
| **Pass@k DS-1000** | `prompt + completion` into HKUNLP `problem.test()`; Chen Pass@k over the binaries |

Detection never re-prepends the prompt. Do not use `find_code_start` here:
that existed in code-watermark because they stored `stub+body` but detected
against the full instruct prefix.

You do **not** need to run `run_generate.py` first. Both
`run_quality.py` and `run_detectability.py` call `generate_or_load`:
on a cache miss (or with `--force_regenerate`) they generate WM/unWM
completions, save them to that path, then continue. Optional standalone
generation:

```bash
python -m experiments.run_generate \
  --algorithm KGW --dataset humaneval --model bigcode/starcoder2-7b \
  --n_samples 20 --max_samples 20 --temperature 0.2 --top_p 0.95 --seed 42
```

### Batched sampling, per-sample keys, cache version 2

The `n_samples` completions for a prompt come from one `generate` call with
`num_return_sequences`, split into chunks of `--gen_batch_size` (default:
`--n_samples`; lower it if a 7B model OOMs). Alongside the speed-up, this is
where each sequence gets its own watermark key.

PF, EXPEdit, and Unbiased(delta) are deterministic given a key: they replace
the sampling randomness with keyed pseudorandomness, so drawing 20 samples
under one key returns 20 byte-identical completions and Pass@10 collapses onto
Pass@1. Every watermark is now a `LogitsProcessor`, and those three draw a
fresh key offset per sequence in `preprocess(batch_size)`.

PF and Unbiased score against a fixed key, so their offsets are stored as
`tasks[].watermarked_key_offsets` and `run_detectability` re-keys per sample
before scoring. EXPEdit's detector minimises over every cyclic alignment of its
key matrix, so it recovers the offset by search and records nothing.

A processor that returns a one-hot (PF, EXPEdit, Unbiased-delta) must apply
temperature and top-p **itself**: HF appends its warpers after custom logits
processors, and `-inf / T` is still `-inf`. Those three therefore build their
own warpers from `TransformersConfig.temperature` / `.top_p`. SynthID and
KGW/SWEET keep full support and let HF warp once. `Unbiased.score_sequence`
applies the same warpers before reweighting, so detection scores the
distribution generation actually sampled from.

Caches carry `meta.cache_version`. `generate_or_load` rejects version 1 —
those predate batching, so PF/Unbiased samples are identical, there is no
`top_p`, and Unbiased/EXPEdit effectively sampled at T=1.0 while the baseline
used 0.2. Rebuild them with:

```bash
bash scripts/regenerate_generations.sh          # DRY_RUN=1 to preview
python scripts/report_generation_diversity.py   # distinct completions per task
```

`regenerate_generations.sh` takes its job list from the caches on disk, copies
each to `outputs/generations_v1/` before overwriting, and skips anything
already at version 2, so it is resumable. Rerun
`run_quality_from_generations.sh` and `run_detectability_from_generations.sh`
afterwards.

`--prompt_mode` (default `completion`) is how the **dataset** prompt is fed to generate. `completion` is fill-in (StarCoder). `instruct` wraps that string with the tokenizer chat template (user turn, `add_generation_prompt=True`) for chat models such as Qwen2.5-Coder-Instruct. This is **not** the same as HumanEvalPack’s dataset-level `instruction + stub` (always applied). Completions are still prompt-stripped for detect; the cache keeps the original dataset prompt.

**Quality — unbiased Pass@k** (Chen et al. Fig. 3):

HumanEval / MBPP use HF `code_eval`. HumanEvalPack (cpp/java/js) uses
`Muennighoff/code_eval_octopack` — see **Install → HumanEvalPack Pass@k (system
packages)** for `g++`, `libssl-dev`, JDK, and Node. DS-1000 uses
HKUNLP `problem.test` + the same Chen estimator. Set `HF_ALLOW_CODE_EVAL=1`.

```bash
export HF_ALLOW_CODE_EVAL=1
python -m experiments.run_quality \
  --algorithm KGW --dataset humaneval --max_samples 10 --n_samples 2 --pass_k 1 2 \
  --reuse_generations

# HumanEvalPack synthesize (C++ / Java / JS). --language is required.
python -m experiments.run_quality \
  --algorithm SynthID --dataset humanevalpack --language cpp \
  --from_huggingface --n_samples 20 --pass_k 1 10

# DS-1000 completion (HKUNLP zip; --library optional)
python -m experiments.run_quality \
  --algorithm SynthID --dataset ds1000 --library numpy \
  --from_huggingface --n_samples 20 --pass_k 1 10
```

Quality JSON under `outputs/quality/`:
`{algorithm}_{dataset_slug}_{model_slug}_n{n_samples}_pass.json`
(e.g. `SynthID_humaneval_Qwen2.5-Coder-7B_n20_pass.json`;
HumanEvalPack/DS-1000 slugs include `-{language}` or `-{library}`).
Same `--language` / `--library` flags apply to
`run_detectability` / `run_detectability_ckpt`.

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

### Robustness attacks (RQ2)

`--attack` edits each cached completion in memory, both watermarked and
unwatermarked, and then detects on the edited text. Generation caches are
never rewritten. Results go to `outputs/detectability/robustness/` with the
attack name in the filename. `run_detectability` and `run_detectability_ckpt`
accept the same flags. The code editors live in
`evaluation/tools/code_attack_editors.py`.

| `--attack` | What it does | Strength flag (default) |
|---|---|---|
| `none` | Clean detection | |
| `whitespace` | Adds or removes blank lines and adds spaces around whole operators and after commas and semicolons | `--whitespace_intensity` (0.5, range 0–1) |
| `identifier_rename` | Renames local variables. Python uses the AST; C++/Java/JS rename simple declarations. Parameters, builtins and keywords are kept | `--rename_frac` (0.8) |
| `dead_code` | Inserts no-op statements: `pass`, unused locals and `if False:` in Python; `/* wm_noop */`, `if (false) { }` and a scoped unused local in C++/Java/JS | `--dead_code_inserts` (2) |
| `word_deletion` | MarkLLM word deletion (text baseline, not code-aware) | `--deletion_ratio` (0.1) |
| `llm_refactor` | OpenAI rewrite of the completion (needs `OPENAI_API_KEY`) | `--llm_model` (`gpt-3.5-turbo`) |

`--attack_seed` (default `--seed`) fixes the edits, so runs at different
`--target_fpr` values score the same attacked text.

What the code attacks preserve:

- `whitespace` keeps the token sequence. String, char, template and regex
  literals, comments, preprocessor lines, indentation and line continuations
  are left alone, and multi-character operators (`**`, `++`, `->`, `>>=`,
  `===`, `::`, ...) are never split.
- `dead_code` in C++/Java/JS inserts only between two statements of a
  statement block. It never inserts after the function's closing brace,
  inside initializers or object literals, before `else`/`catch`/`case`, or in
  a `for` header, so every insert is reachable (Java rejects unreachable
  statements). Completions with no such spot are left unchanged.
- On real HumanEvalPack completions, every program that compiled before the
  attack still compiles after `whitespace` or `dead_code` (`g++`, `javac`,
  `node --check`). On Python, `whitespace` leaves the AST unchanged.
- In Python, `identifier_rename` and `dead_code` rebuild the code with
  `ast.unparse`, so they also normalize formatting and drop comments.

Single run:

```bash
python -m experiments.run_detectability \
  --algorithm KGW --dataset humanevalpack --language js \
  --model Qwen/Qwen2.5-Coder-7B --n_samples 20 --max_samples 164 \
  --generations_path outputs/generations/KGW_humanevalpack-js_Qwen2.5-Coder-7B_n20_T1.json \
  --temperature 1.0 --reuse_generations --detect_sample_index 0 \
  --rule target_fpr --target_fpr 0.01 \
  --attack whitespace --whitespace_intensity 0.5
```

Batch over a folder of caches. Extra arguments are appended after the
script's own `--attack none`, and argparse keeps the last value:

```bash
for attack in whitespace identifier_rename dead_code; do
  for fpr in 0.01 0.05; do
    GENERATIONS_DIR=outputs/attack_T1 \
    ALGORITHMS="KGW SynthID Unbiased EXPEdit" \
    SKIP_EXISTING=0 \
    LOG_DIR=outputs/logs/attack_${attack} \
      bash scripts/run_detectability_from_generations.sh --attack "$attack" --target_fpr "$fpr"
  done
done
```

- Keep `SKIP_EXISTING=0`. The skip check looks for the clean (`--attack none`)
  file, so with `SKIP_EXISTING=1` every attack job is skipped.
- The strength flags are not in the output filename. To compare strengths,
  give each one its own `--output_dir`.
- Use a separate `LOG_DIR` per attack. Logs are named per cache, so otherwise
  attack runs append to the clean detection logs.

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

Defaults: `--n_samples 20`, `--pass_k 1 10`, `--temperature 0.2`, `--reuse_generations`, `--target_fpr 0.01`. Use `--force_regenerate` to overwrite the cache. `--pass1_judger` is a Python-`exec` smoke check for HumanEval/MBPP and HKUNLP `problem.test` on sample 0 for DS-1000; do not use it for HumanEvalPack C++/Java/JS (OctoPack is the official path).

## Datasets and judging

Prompts and references follow [code-watermark](../code-watermark) `lm_eval` tasks, while keeping MarkLLM-style `{task, test, entry_point}` dicts.

| Loader | Local path | Prompt style | Official Pass@k | `eval_mode` |
|---|---|---|---|---|
| `HumanEvalDataset` | `dataset/human_eval/test.jsonl` | Full prompt incl. `>>>` doctests | `code_eval` | `humaneval_check` |
| `MBPPDataset` | `dataset/mbpp/` | 3-shot InCoder (default) | `code_eval` | `mbpp_asserts` |
| `DS1000Dataset` | `dataset/ds1000/` (HKUNLP zip) | Completion `prompt` | `problem.test` + Chen | `ds1000_harness` |
| `HumanEvalPackDataset` | `dataset/humanevalpack/{cpp,java,js}.jsonl` | Instruct gen (`instruction` + stub); judge on bare stub | `code_eval_octopack` | `humanevalpack` |

`--from_huggingface` downloads HumanEvalPack per language (does not overwrite a single shared JSONL) and the HKUNLP DS-1000 zip into `dataset/ds1000/` (gitignored). Synthesize-only for HumanEvalPack; completion-only for DS-1000 (no insertion).

## Experiments

Run from `evaluate-code-watermark/`.

Shared flags include: `--algorithm`, `--dataset`, `--model`, `--dtype` (default `bfloat16`), `--prompt_mode {completion,instruct}` (default `completion`), `--language {cpp,java,js}` (required for HumanEvalPack), `--library` (optional DS-1000 filter), `--n_samples`, `--pass_k`, `--temperature`, `--seed`, `--reuse_generations` / `--force_regenerate`, `--generations_path`, `--detect_sample_index` (RQ2: score the `i`-th sample per prompt when `n_samples > 1`), `--from_huggingface`, `--mbpp_zero_shot`, … Device/dtype are independent of `--detector native` vs `gof`. HumanEvalPack Pass@k needs system packages per **Install** (`g++` + `libssl-dev` for C++; JDK for Java; Node for JS).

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

## Scripts (`scripts/`)

Shell helpers for batch RQ2 generation+detection and for re-scoring existing caches.
Run from `evaluate-code-watermark/`. Extra CLI flags are forwarded to the underlying
`python -m experiments.*` call (e.g. `--dtype float32`).

### Checkpointed detectability batches (`run_detectability_ckpt`)

Resume-safe: re-run the same script after a crash; completed units in
`outputs/detect_ckpt/*.jsonl` are skipped. Do **not** pass `--force_regenerate`
unless you intend to wipe progress.

| Script | Algorithm | Typical matrix |
|---|---|---|
| `run_synthid_ckpt_batch.sh` | SynthID | HumanEval, MBPP, HumanEvalPack (java/cpp/js), DS-1000 numpy × Qwen / OpenCoder / StarCoder2 |
| `run_pf_ckpt_batch.sh` | PF | Same |
| `run_unbiased_ckpt_batch.sh` | Unbiased | Same |
| `run_expedit_ckpt_batch.sh` | EXPEdit | Same (EXPEdit/ITSEdit detectors can be slow) |

Each job logs to `outputs/logs/{label}.log` and, on completion, writes the shared
`outputs/generations/{algorithm}_{slug}_{model}_n{n_samples}.json` cache.

### Rebuild every generation cache (`regenerate_generations.sh`)

Regenerates all version-1 caches under batched, re-keyed, temperature-consistent
sampling — see **Batched sampling, per-sample keys, cache version 2**. Env:
`ALGORITHMS` (cache-stem prefix filter), `GEN_BATCH_SIZE` (default 20),
`TEMPERATURE` (0.2), `TOP_P` (0.95), `MAX_NEW_TOKENS` (200), `DRY_RUN`,
`ARCHIVE_DIR` (default `outputs/generations_v1`).

`report_generation_diversity.py` prints mean distinct completions per task and
exits non-zero if any cache is collapsed (every sample identical).

### Re-score existing generation caches

Use these when `outputs/generations/` already has WM/unWM samples and you only
need RQ1 or RQ2 metrics (no regeneration).

**Detectability** — `run_detectability_from_generations.sh`

- Scans `outputs/generations/` (default algorithms: `PF Unbiased KGW SWEET`; set
  `ALGORITHMS=""` to process every `*.json` cache).
- Calls `experiments.run_detectability` with `--generations_path`, `--reuse_generations`,
  `--detect_sample_index 0`, `--rule target_fpr --target_fpr 0.01`.
- `SKIP_EXISTING=1` skips when the matching file under `outputs/detectability/clean/` exists.

```bash
bash scripts/run_detectability_from_generations.sh
ALGORITHMS="KGW SWEET" SKIP_EXISTING=1 bash scripts/run_detectability_from_generations.sh
```

**Pass@k quality** — `run_quality_from_generations.sh`

- Scans all `outputs/generations/*.json` caches (optional `ALGORITHMS` filter).
- Sets `HF_ALLOW_CODE_EVAL=1` and calls `experiments.run_quality` with `--pass_k 1 10`
  (override via `PASS_K="1 10"`).
- Skips non-cache files: misnamed detect_ckpt artifacts (`*_n*_m*.json` or JSONL
  checkpoint lines in `generations/`). Finish `run_detectability_ckpt` to produce a
  proper `{algorithm}_{slug}_{model}_n{n_samples}.json` before running quality.
- `SKIP_EXISTING=1` skips when the matching `outputs/quality/*_pass.json` exists.

```bash
bash scripts/run_quality_from_generations.sh
SKIP_EXISTING=1 bash scripts/run_quality_from_generations.sh
```

### Offline cache repair

`postprocess_generations_cache.py` — stop-truncate an existing generations JSON
in place (see Pass@k section above). Invoked as
`python -m scripts.postprocess_generations_cache`.

### GoF detection and analysis

Batch GoF (pivot sum / Tr-GoF / Kuiper) on existing generation caches:

```bash
# Example: Unbiased vs human negatives (uses config/Unbiased.json)
python -m experiments.run_gof_detect \
  --algorithm Unbiased --generations_path outputs/generations/Unbiased_humaneval_starcoder2-7b_n20_T1.json \
  --attack none --tests fisher hc kuiper \
  --unbiased_context completion --negatives human \
  --null_cache_dir outputs/gof/null_cache --output_dir outputs/gof

python scripts/summarize_gof.py --gof_dir outputs/gof --out outputs/gof/summary
```

Information-ceiling analysis (entropy budgets + AUROC by entropy bin):

```bash
python scripts/compute_sample_entropy.py \
  --generations_paths outputs/generations/Unbiased_*_n20_T1.json \
  --output_dir outputs/entropy --skip_existing

python scripts/analyze_gof_power.py --negatives human \
  --gof_dir outputs/gof --detect_dir outputs/detectability/clean \
  --entropy_dir outputs/entropy --out_dir outputs/gof/analysis
```

### Paper figures and tables

Rendered PDFs under `notebooks/figures/` and LaTeX under `tables/` / `figures/`
are **gitignored** (keep them next to the paper, not in this repo). Regenerate
from `outputs/` with [`notebooks/paper_main_results.py`](notebooks/paper_main_results.py):

```bash
# Grouped quality–detectability bars (vs human)
python3 - <<'PY'
import sys; sys.path.insert(0, "notebooks")
from paper_main_results import FIG_DIR, _model_panels, load_frames, plot_grouped_bars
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
PY

# GoF vs native, temperature lines, frontier, information ceiling, SpS
python3 - <<'PY'
import sys; sys.path.insert(0, "notebooks")
from paper_main_results import (
    FIG_DIR, load_frames, load_gof_summary, load_sps,
    plot_gof_vs_native, plot_gof_by_temperature, plot_gof_frontier,
    plot_information_ceiling, plot_temperature_lines, plot_sps_tradeoff,
    write_sps_table, write_sps_mws_mse_table,
)
_, _, joined = load_frames(negatives="human")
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

# Optional: regenerate the full appendix LaTeX bundle into tables/
python notebooks/paper_main_results.py appendix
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

- `watermark/` — seven algorithms + `AutoWatermark` / `AutoConfig`
- `detection/gof/` — GoF `detect_utils`, Irwin–Hall PIT, `GoFDetector` adapter
- `evaluation/` — datasets, pipelines, `pass_at_k`, `code_completion`, editors/analyzers
- `experiments/` — `generation_cache.py`, `run_generate.py`, RQ runners
- `scripts/` — batch `run_*_ckpt_batch.sh`, `run_*_from_generations.sh`, GoF/SpS helpers, entropy analysis
- `notebooks/paper_main_results.py` — regenerate paper figures/tables from `outputs/`
- `visualize/`, `font/` — MarkLLM visualization assets
- `config/` — per-algorithm JSON configs (paper defaults: SynthID bernoulli+top-k 40, Unbiased `ignore_history=0`)
- `dataset/` — HumanEval/MBPP JSONL; HumanEvalPack/DS-1000 downloaded locally (gitignored)
- `outputs/` — local generation / quality / detect / GoF / SpS caches (gitignored)
- `tables/`, `figures/`, `notebooks/figures/` — local paper artifacts only (gitignored)

## Recent additions (scripts & naming)

| Item | Role |
|---|---|
| `scripts/run_synthid_ckpt_batch.sh` | Batch `run_detectability_ckpt` for SynthID across datasets/models |
| `scripts/run_pf_ckpt_batch.sh` | Same for PF |
| `scripts/run_unbiased_ckpt_batch.sh` | Same for Unbiased |
| `scripts/run_expedit_ckpt_batch.sh` | Same for EXPEdit |
| `scripts/run_detectability_from_generations.sh` | RQ2 detect on existing `outputs/generations/` caches |
| `scripts/run_quality_from_generations.sh` | RQ1 Pass@k on existing caches; skips misnamed ckpt JSONL |
| `scripts/regenerate_generations.sh` | Rebuild all version-1 caches with batched re-keyed sampling |
| `scripts/report_generation_diversity.py` | Mean distinct completions per task; flags collapsed PF/Unbiased caches |
| `tables/detectability_clean.tex` | Paper-ready detectability tables from `outputs/detectability/clean/` |

**Naming / behavior tweaks**

- **Quality JSON** — `outputs/quality/{algorithm}_{dataset_slug}_{model_slug}_n{n_samples}_pass.json`
  (always includes model slug so the same algorithm+dataset with different LMs do not overwrite).
- **Batched generation** — every watermark is a `LogitsProcessor`; `n_samples`
  completions come from one `generate` with `num_return_sequences`. PF, EXPEdit,
  and Unbiased(delta) draw a per-sequence key offset so Pass@k is not a single
  keyed draw repeated 20 times (see **Batched sampling, per-sample keys**).
- **Pruned MarkLLM fork** — seven watermark algorithms (SynthID, Unbiased, EXPEdit, ITSEdit, PF,
  KGW, SWEET); removed unused text-only datasets and methods. Restored `visualize/`, `font/`,
  `requirements.txt` from upstream MarkLLM.

## Changes since `648a1d9` (Update json naming in detectability.clean path)

Stop-truncated shared cache, ROC-style TPR@FPR, fixed-threshold mode,
skip-not-score for short completions, `--prompt_mode`, and HumanEvalPack /
DS-1000 wiring. Do **not** commit `outputs/`, downloaded MBPP/HumanEvalPack
JSONL, the DS-1000 zip/tree, or rebuilt Cython `levenshtein.c`.

### Added

| File | Role |
|---|---|
| `evaluation/tools/code_completion.py` | HumanEval/MBPP stop lists, HEP `remove_last_block`, Java `main`/`Main` strip, DS-1000 SOLUTION prefix/stops, chat-template `format_generation_prompt` |
| `evaluation/tools/humanevalpack_eval.py` | OctoPack language map, cpp/java program tweaks, timeouts/workers |
| `evaluation/tools/cpp_exec.py` | Sandboxed C++ Pass@k runner (rlimits, process-group kill, toolchain guard) |
| `evaluation/tools/ds1000_harness.py` | HKUNLP zip download + completion-mode problem load |
| `scripts/postprocess_generations_cache.py` | Offline stop-truncate an existing `outputs/generations/` JSON (avoid regenerating) |
| `scripts/run_synthid_ckpt_batch.sh` | Batch SynthID `run_detectability_ckpt` jobs |
| `scripts/run_pf_ckpt_batch.sh` | Batch PF ckpt jobs |
| `scripts/run_unbiased_ckpt_batch.sh` | Batch Unbiased ckpt jobs |
| `scripts/run_expedit_ckpt_batch.sh` | Batch EXPEdit ckpt jobs |
| `scripts/run_detectability_from_generations.sh` | Batch RQ2 detect from existing generation caches |
| `scripts/run_quality_from_generations.sh` | Batch RQ1 Pass@k from existing generation caches |
| `scripts/regenerate_generations.sh` | Rebuild version-1 caches (batched generate, per-sample keys, T=0.2 / top_p=0.95) |
| `scripts/report_generation_diversity.py` | Distinct-completion report; exits non-zero if a cache is collapsed |
| `tables/detectability_clean.tex` | LaTeX detectability result tables |
| `scripts/__init__.py` | Package marker so `python -m scripts.postprocess_generations_cache` works |
| `test/test_code_completion.py` | Stop-cut / nested-`if` / column-0 helper tests |
| `test/test_detect_short_sequence.py` | Skip contract for KGW/SWEET/Unbiased/PF/EXPEdit/ITSEdit when too short |
| `test/test_watermark_batching.py` | Per-sample keys, temperature/top-p on one-hot processors, cache version 2 |
| `test/test_pf_generate.py` | End-to-end batched `generate` diversity + detect round-trip on gpt2 |

### Edited

| File | What changed |
|---|---|
| `experiments/common.py` | `--prompt_mode {completion,instruct}`; `--top_p` / `--gen_batch_size`; `trust_remote_code=True` on model/tokenizer load |
| `experiments/generation_cache.py` | Batched `num_return_sequences`; `cache_version` 2; `watermarked_key_offsets` |
| `experiments/run_detectability.py` | Re-keys PF/Unbiased per sample; `--threshold_mode`; ROC TPR@FPR; skip `invalid` |
| `experiments/run_detectability_ckpt.py` | Same detect / skip / threshold logic; language-aware ckpt names |
| `experiments/run_quality.py` | `code_eval` (HE/MBPP), OctoPack java/js + sandboxed C++ runner (HEP), HKUNLP `problem.test` + Chen (DS-1000); quality JSON includes model slug |
| `watermark/pf/pf.py` | `PFLogitsProcessor` (batched generate, per-sample key offsets; dropped the 1-D `max_seq_len` loop) |
| `watermark/exp_edit/exp_edit.py` | `EXPEditLogitsProcessor` with counter/shift; temperature applied before exp-sampling |
| `watermark/unbiased/unbiased.py` | Per-sample key offsets; warps before delta-reweight; per-row context history |
| `watermark/synthid/synthid.py` | No internal temperature; `preprocess` resets tournament state per `generate` |
| `watermark/base.py` | `generate_*_batch`, `KeyedProcessorMixin`, `build_sampling_warpers` |
| `evaluation/dataset.py` | HEP requires `--language {cpp,java,js}`; DS-1000 loads HKUNLP zip not HF JSONL |
| `evaluation/tools/pass_at_k.py` | `assemble_program`: HEP stub+body; DS-1000 `task + completion.strip()` |
| `evaluation/tools/text_quality_analyzer.py` | `DS1000Judger` via HKUNLP `problem.test` (no longer a stub) |
| `evaluation/tools/success_rate_calculator.py` | `get_roc_auc` / `get_tpr` / `find_code_start`; `FundamentalSuccessRateCalculator` score+threshold cuts; dynamic `target_fpr` uses ROC TPR |
| `watermark/synthid/synthid.py` | Length `<= ngram_len` → `invalid` / `score=None` (not 0.5); empty `unfold`; bfloat16 `.float()` before numpy |
| `watermark/kgw/kgw.py`, `sweet/sweet.py`, `unbiased/unbiased.py`, `pf/pf.py`, `exp_edit/exp_edit.py`, `its_edit/its_edit.py` | Same `unscored_detection` skip in `detect_watermark` (prefix/n-gram/empty) |
| `watermark/base.py` | Shared `unscored_detection` / `min_detect_context_len` |
| `detection/gof/adapter.py`, `detection/gof/wrapper.py` | Skip / `invalid` for empty or short SynthID pivots |
| `evaluation/dataset.py` | MBPP few-shot: read problem text from `text` **or** HF `prompt` |
| `test/test_detectability_metrics.py`, `test/test_dataset_contracts.py`, `test/test_pass_at_k.py`, `test/test_code_completion.py` | ROC TPR@FPR, skip counts, HEP/DS-1000 assembly and stop contracts |
| `README.md` | HumanEvalPack / DS-1000, Pass@k vs detect, `--language` / `--library` |

## Status

Pass@k + shared generations are wired for HumanEval/MBPP, HumanEvalPack (cpp/java/js via OctoPack), and DS-1000 (HKUNLP `problem.test` + Chen). `run_detectability` / `run_quality` generate-on-miss into `outputs/generations/`. P-value detectors use `resolve_reverse` (not `-log(p)`). Short gens are skipped, not scored 0.5. EXPEdit/ITSEdit GoF pivots are follow-ups.
