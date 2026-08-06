# Results — RQ2: Clean Detectability

**Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (float32)
**Dataset:** HumanEval, n = 20 prompts
**Generation:** 200 new tokens per sample
**Detector:** each algorithm's native `detect_watermark`, no attack (`--attack none`)
**Thresholding:** `DynamicThresholdSuccessRateCalculator`, `rule="best"`

## Main comparison

| Algorithm | TPR | FPR | F1 | ACC | AUROC |
|-----------|-----:|-----:|------:|------:|------:|
| PF        | 1.00 | 0.10 | 0.952 | 0.950 | **0.990** |
| SWEET     | 0.85 | 0.00 | 0.919 | 0.925 | 0.906 |
| KGW       | 0.90 | 0.05 | 0.923 | 0.925 | 0.897 |
| Unbiased  | 0.80 | 0.10 | 0.842 | 0.850 | 0.882 |
| EXPEdit   | 0.90 | 0.20 | 0.857 | 0.850 | 0.863 |
| SynthID   | 0.85 | 0.40 | 0.756 | 0.725 | 0.728 |
| ITSEdit   | 0.75 | 0.45 | 0.682 | 0.650 | 0.634 |

Raw scores are in `outputs/detectability/clean/{ALGO}_humaneval_n20.json`.

### Reading the ITSEdit row

**Rank ITSEdit by AUROC (0.634), not by TPR/ACC.** Its `TPR 0.75 / FPR 0.45` comes from a
`rule="best"` threshold search over two heavily overlapping distributions; the chosen
operating point buys recall almost entirely with false positives. At the configured
`p_threshold = 0.1` the honest operating point is **TPR 3/20 at FPR 2/20** — no usable
discrimination.

The same caveat applies in principle to the other six, but their classes separate well
enough that the selected threshold is meaningful.

ITSEdit p-values (lower = more watermarked):

```
watermarked  : 0.406 0.930 0.810 0.710 0.364 0.454 0.646 0.950 0.320 0.762
               0.758 0.048 0.370 0.940 0.606 0.402 0.730 0.062 0.024 0.834   mean 0.556
unwatermarked: 0.794 0.800 0.830 0.956 0.724 0.082 0.834 0.070 0.898 0.716
               0.572 0.720 0.778 0.852 0.816 0.914 0.850 0.408 0.612 0.306   mean 0.677
```

The distribution is shifted in the correct direction and three samples detect below
p = 0.07, but the overlap dominates.

## Configuration deviations from the shipped defaults

One algorithm config differs from the values committed in `config/`:

- **`config/SynthID.json`: `top_k: 40` added.** Required, not optional: continuous SynthID
  compares every candidate against every other, allocating a `top_k x top_k` mask per
  layer, which is 151936^2 x 4B = 92 GB unbounded. The consequence is that SynthID's text
  is generated under top-40 sampling while the other six are not, so its 0.728 is measured
  under a slightly different sampling regime.

## Direction convention

`KGW`, `SWEET`, `SynthID`, `PF` return a statistic where **higher = watermarked**.
`Unbiased`, `EXPEdit`, `ITSEdit` return a **p-value**, where lower = watermarked; these are
scored with `reverse=True`, and AUROC is computed after orienting scores so higher always
means "more watermarked". An AUROC below 0.5 for this group indicates a misconfiguration —
see `run_detectability.py:59`.

## Bugs fixed in `watermark/its_edit/its_edit.py`

ITSEdit did not run to completion in earlier attempts and its detector was scoring noise.
Four defects were found and fixed. Only the last two changed the numbers.

1. **KV cache never used in `generate_rnd`.** `past_key_values` was assigned but never fed
   back, so every decoding step re-ran a forward pass over the entire growing sequence,
   re-materialising a `[1, L, 151936]` float32 logit tensor per step. Fixed to feed only the
   newest token once a cache exists, matching `generate()`. Memory during generation is now
   flat (verified: RSS constant, VRAM drift +21 MB across 200 steps, attributable to the
   growing KV cache).

2. **RNG reseeded inside the sampling loop.** `torch.manual_seed(key)` was called every
   step, pinning the global RNG to an identical state before each `torch.multinomial` draw.
   Moved to before the loop. Affects the unwatermarked baseline's validity.

3. **EOS token hardcoded to id 2** (LLaMA's `</s>`). On Qwen2.5 id 2 is an ordinary
   byte-level token, and the real terminators are 151643 `<|endoftext|>` / 151645
   `<|im_end|>`. `clip()` now resolves EOS ids from the tokenizer and the model's
   `generation_config`, and is applied to the unwatermarked path as well (it previously ran
   only on watermarked text, making the two sides non-comparable).

4. **Generation and detection used different watermark keys.** `generate_watermarked_text`
   drew its key seeds from the ambient global RNG, while `detect_watermark` reseeds to
   `config.key` and derives seeds from that. The detector was testing against a key the text
   was never watermarked with. Verified directly: the detector always uses seed 3421126067,
   while generation used a different seed on every sample. Fixed by seeding with
   `config.key` before drawing, mirroring the detector.
   **Effect: AUROC 0.465 → 0.603.**

5. **`random_offset` accepted and ignored.** `generate()` took a `random_offset` parameter
   and then unconditionally set `offset = torch.zeros(...)`, so every sample was watermarked
   starting at `xi[0]` — while `adjacency()` still searched all `pseudo_length = 256` cyclic
   offsets and took the minimum, paying a full multiple-comparison penalty for a
   randomisation that never occurred. The reference implementation has
   `offset = torch.randint(n, ...) if random_offset else torch.zeros(...)`; the conditional
   had been dropped. EXPEdit's sibling code does randomise
   (`shift = torch.randint(pseudo_length, (1,))`), so ITSEdit was the inconsistent one.
   Fixed by honouring the flag, which restores consistency with EXPEdit's threat model.
   **Effect: AUROC 0.603 → 0.619 (within noise, as expected — this is a correctness fix,
   not a power fix).**

All five effect figures above were measured at `n_runs = 100` while that value was
temporarily in `config/ITSEdit.json`, so they are comparable to each other but not to the
headline number. The reported **AUROC 0.634** is the final run at the shipped
`n_runs = 500` and **supersedes the earlier 0.619 result**; the two differ only in
permutation-test replicate count. All 40 generated texts are byte-identical between the two
runs (generation is seeded per sample index), so `n_runs` is cleanly isolated as the only
changed variable. Raising it also made the threshold search less degenerate:
`TPR 1.00 / FPR 0.95` at 100 runs became `TPR 0.75 / FPR 0.45` at 500.

## Why ITSEdit underperforms on code

Diagnostics confirm the watermark is present and correctly aligned — the failure is
statistical, not a further bug:

- `corr(η, xi)` = **+0.28 to +0.40** on every sample inspected, where η is the normalised
  token rank under the key permutation. The signal is real.
- The true offset is the best or near-best alignment (rank 0–16 out of 256), so nothing is
  misaligned.
- Only **23–40 distinct η values across 200 tokens**. Code generation is low-entropy; where
  the model is confident the sampled token — and therefore η — repeats, contributing noise
  rather than evidence.
- Detection power does **not** grow with sequence length (`corr(len, p) = +0.10`), because
  the 256-offset minimum drags the permutation-test null down as fast as the observed
  statistic falls.

Tokenizer round-trip was also checked as a candidate cause and largely ruled out: 4 of 5
samples re-encode identically. The one that diverged (a `' ["'` → `' ['` merge-boundary
split) degraded from p = 0.090 to p = 0.350, so the effect is real but affects a minority of
samples and does not explain the overall result.

> **Footnote — oracle-offset variant.** Restricting detection to the true offset instead of
> searching all 256 (i.e. assuming the offset is known, which is only valid when robustness
> to cropping is not required) raises detection sharply: on a 6-sample probe, **TPR 5/6 at
> FPR 0/6** at `p ≤ 0.1`, versus 1/6 under the offset scan. Per-sample watermarked p-values
> fell 0.450 → 0.080, 0.740 → 0.050, 0.260 → 0.010, 0.610 → 0.030, while unwatermarked
> scores were unaffected or improved. This shows where ITS-Edit's detection power goes when
> cropping-robustness isn't required. **These numbers are deliberately excluded from the
> main table**, since the offset scan is what makes ITSEdit comparable to EXPEdit; they are
> reported only as a characterisation of the method.

## Appendix: Debugging Journey & Issues Encountered

This project's evaluation harness is adapted from MarkLLM and partly AI-assisted; several
real defects were found and fixed while reviewing and running it. This section documents
them for transparency, separate from the results themselves.

### Cross-algorithm bugs (affected the whole comparison)

| Bug | Symptom | Fix |
|---|---|---|
| Score-orientation mismatch | 3 of 7 algorithms (Unbiased, EXP-Edit, ITS-Edit) report "lower = watermarked," the other 4 report "higher = watermarked." The harness treated all 7 identically, inverting results for the three lowest-distortion, edit-robust algorithms — caught because Unbiased's AUROC came back at 0.21, below random chance. | `resolve_reverse()` added to `run_detectability.py`, orienting each algorithm by its own decision rule. |
| Vocab-size mismatch | Watermark tables sized by tokenizer length, not the model's actual output dimension. Qwen pads its output layer above the tokenizer length, causing an `IndexError` in PF. | Table size now read from the model's output embedding. |
| Unbiased dtype/overflow | Crashed on bfloat16 models; separately, a float32 sum silently overflowed, corrupting its p-value without crashing. | Cast to float32 at the numpy boundary, accumulate in float64. |
| PF numpy2 incompatibility | `float()` on a size-1 array, removed in numpy ≥ 2. | Explicit array reduction. |
| SynthID OOM + broken top-k | Continuous g-value scoring compares every candidate against every other — unbounded, this allocates ~92 GB on a 151,936-token vocabulary. The bounded (`top_k`) code path existed but never scattered its result back to the full vocabulary, so it was dead code. | `top_k` now read from config; results scattered back to a full, masked vocabulary tensor. |
| ITS-Edit unloadable | Constructor required `transformers_config` positionally, incompatible with the project's standard `AutoWatermark.load()` entrypoint. | Signature aligned with the other six algorithms. |
| Windows Cython portability | `long` is 64-bit on Linux/macOS but 32-bit under MSVC on Windows; the shipped kernel assumed the former, rejecting 64-bit token-id buffers with a shape error on Windows. | `long[:]` → `np.int64_t[:]` in the `.pyx` source — a genuine cross-platform fix, not a workaround. |

### Infrastructure obstacles

- Python 3.13 was incompatible with a pinned dependency; moved to a 3.11 virtual environment.
- No CUDA-enabled PyTorch build was installed initially (silent CPU fallback); installed the
  correct build for this GPU's architecture.
- No C compiler was available for the Cython extensions; validated a pure-numpy fallback
  first (error ≤ 1.1e-5 vs. the original `.pyx` logic across 240 random cases), later
  installed the real compiler.
- Two host BSODs (bugcheck `HYPERVISOR_ERROR`, byte-identical parameters) occurred during
  ITS-Edit's heaviest run. Not conclusively traced to this code, but the run's excessive,
  unnecessary GPU load (see KV-cache bug below) is a plausible contributing factor. Built a
  per-sample checkpointed runner (`run_detectability_ckpt.py`) afterward so a crash costs at
  most one in-flight sample, with seeding that makes a resumed run bit-identical to an
  uninterrupted one.

### ITS-Edit-specific bugs (see main body for full diagnostics)

1. **KV cache never used** — every decoding step re-ran a forward pass over the entire
   sequence instead of just the newest token, multiplying GPU work ~200x and plausibly
   contributing to the host instability above.
2. **RNG reseeded inside the sampling loop** — degenerate, correlated sampling.
3. **EOS token hardcoded to LLaMA's id (2)** — meaningless on Qwen's tokenizer; the real
   terminators were never checked.
4. **Generation/detection key mismatch** — text was watermarked with one random key per
   sample while the detector checked against a fixed key; the detector was scoring noise.
   (AUROC 0.465 → 0.603.)
5. **`random_offset` accepted and silently ignored** — detection paid a full 256-way
   multiple-comparison penalty for a randomization that never occurred. (AUROC 0.603 → 0.619;
   both measured at n_runs=100. The final reported figure is 0.634 at the shipped
   n_runs=500 — see "Bugs fixed" section above.)

### Academic-integrity decisions

- **AUROC computation verified, not assumed.** Recomputed AUROC from each result file's raw
  stored scores using the checkpointed runner's formula; matched every stored value exactly
  (delta 0.0000, all seven algorithms). This confirms the metric computation, not that the
  six baselines' generation is reproducible — that script was lost to a crash and was never
  seeded, so it cannot be regenerated bit-for-bit.
- **Declined a shortcut that would have inflated ITS-Edit's score.** Restricting detection to
  the true offset instead of scanning all 256 raises ITS-Edit's apparent power sharply, but
  only by dropping robustness to text truncation/cropping — which would make it incomparable
  to EXP-Edit and unsound going into the cropping-robustness experiments (RQ3). Kept the
  honest, offset-scanning result in the main table; reported the shortcut as a footnote only.
- **Declined to publish a statistically under-powered number to save time.** ITS-Edit's
  `n_runs` was temporarily reduced from 500 to 100 for a faster turnaround; restored to 500
  before finalizing, since the reduced setting added meaningful noise exactly where ITS-Edit's
  watermarked/clean distributions overlap.

### Metrics glossary

For a fixed detection threshold, each generated text falls into one of four buckets:

| | Predicted watermarked | Predicted clean |
|---|---|---|
| **Actually watermarked** | True Positive (TP) | False Negative (FN) |
| **Actually clean** | False Positive (FP) | True Negative (TN) |

- **TPR (True Positive Rate / Recall)** = TP / (TP + FN) — of all watermarked text, what
  fraction did we correctly catch?
- **FPR (False Positive Rate)** = FP / (FP + TN) — of all clean text, what fraction did we
  wrongly flag as watermarked? Lower is better.
- **ACC (Accuracy)** = (TP + TN) / total — overall fraction correctly classified.
- **F1** = harmonic mean of precision and recall — balances catching watermarked text against
  not over-flagging clean text.
- **AUROC** = probability the detector ranks a random watermarked sample above a random clean
  sample, averaged over *every possible* threshold — the standard way to compare detectors
  without committing to one operating point. 0.5 = no better than random guessing; 1.0 =
  perfect separation. **A value below 0.5 is not "weak" — it is the signature of an inverted
  or misconfigured detector** (see the score-orientation bug above).

TPR/FPR/ACC in this document's main table are reported at the threshold chosen by
`DynamicThresholdSuccessRateCalculator(rule="best")` — the threshold that maximizes accuracy
on this sample. AUROC does not depend on that choice and is the more reliable number for
ranking algorithms, especially where classes overlap heavily (see the ITS-Edit caveat above).

## Reproducing

The six non-ITSEdit results were produced by an earlier script that did not survive a host
crash; they carry an `auroc` field that `run_detectability.py` does not emit. ITSEdit was
re-run with `experiments/run_detectability_ckpt.py`, which reproduces that schema (AUROC
oriented by `lower_score_is_watermarked`) so all seven rows are comparable.

**Baseline AUROC computation verified.** Recomputing AUROC from each file's own stored
`wm_scores` / `unwm_scores` with the checkpointed runner's formula reproduces every stored
value exactly (delta = 0.0000 for all seven, including the six baselines whose generating
code is lost). The orientation convention is therefore identical across all rows, and the
AUROC column is internally consistent:

| Algorithm | stored | recomputed | delta |
|-----------|-------:|-----------:|------:|
| PF        | 0.9900 | 0.9900 | 0.0000 |
| SWEET     | 0.9062 | 0.9062 | 0.0000 |
| KGW       | 0.8975 | 0.8975 | 0.0000 |
| Unbiased  | 0.8825 | 0.8825 | 0.0000 |
| EXPEdit   | 0.8625 | 0.8625 | 0.0000 |
| SynthID   | 0.7275 | 0.7275 | 0.0000 |
| ITSEdit   | 0.6338 | 0.6338 | 0.0000 |

Note this verifies the **metric computation**, not the generation pipeline. A full KGW
re-run through the checkpointed runner gives AUROC **0.910 vs the stored 0.8975** — the
scores are not bit-identical because generation is stochastic and unseeded in the original
script, so this is an independent re-sample rather than a reproduction. The 0.013 gap is
consistent with n = 20 sampling noise and confirms the pipeline agrees in magnitude and
orientation, but the baselines' exact numbers cannot be regenerated.

```bash
python -m experiments.run_detectability_ckpt \
    --algorithm ITSEdit --dataset humaneval \
    --model Qwen/Qwen2.5-Coder-1.5B-Instruct --max_samples 20
```

`run_detectability_ckpt.py` appends each finished sample to
`outputs/detect_ckpt/{ALGO}_n{N}.jsonl` with `flush()` + `fsync()` before starting the next,
and stores the generated text alongside the score. A hard crash costs at most the single
in-flight sample; re-running the identical command resumes and tolerates a truncated final
line. Generation is seeded per sample index, so a resumed run is bit-identical to an
uninterrupted one.

Superseded ITSEdit runs are kept under `outputs/_prefix_bug_archive/` for reference:
`*_SEEDBUG.*` (mismatched keys, AUROC 0.465), `*_ZEROOFFSET.*` (keys fixed, offset not
randomised, AUROC 0.603), and `*_NRUNS100.*` (all fixes applied but `n_runs = 100`,
AUROC 0.619). All three were run at `n_runs = 100`; the reported result uses the shipped
`n_runs = 500`.

## Host stability note

Two BSODs occurred during earlier ITSEdit runs. Both were bugcheck `0x00020001`
(HYPERVISOR_ERROR) with byte-identical parameters, plus one earlier `0x00000101`
(CLOCK_WATCHDOG_TIMEOUT). Neither is `VIDEO_TDR_FAILURE`, and there were no display-driver
timeout events (4101/4102) in the log. HVCI / Memory Integrity is active on this host. The
crashes were **not** traced to the code — the KV-cache defect made generation far heavier
than necessary and plausibly exposed an underlying instability, but no causal link was
established, and the minidumps were not analysed (they require elevation and no debugger is
installed). Both post-fix 20-sample runs completed without incident.
