# Copyright 2024–2025 evaluate-code-watermark.
#
# Unbiased Pass@k estimator from Chen et al. (2021), Figure 3:
#   Evaluating Large Language Models Trained on Code
#   pass@k := E[ 1 - C(n-c, k) / C(n, k) ]

from __future__ import annotations

from math import comb
from typing import Iterable, List, Sequence, Union

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Numerically stable unbiased estimator of pass@k for one problem.

    Parameters
    ----------
    n : int
        Total number of samples generated for the problem (n >= k).
    c : int
        Number of samples that pass unit tests (0 <= c <= n).
    k : int
        Target k in pass@k (k >= 1).

    Returns
    -------
    float
        Unbiased estimate in [0, 1].
    """
    if n < 0 or c < 0 or k < 1:
        raise ValueError(f"Invalid args: n={n}, c={c}, k={k}")
    if c > n:
        raise ValueError(f"c ({c}) cannot exceed n ({n})")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_k_comb(n: int, c: int, k: int) -> float:
    """Same estimator via binomial coefficients (for small n unit tests)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def mean_pass_at_k(
    n_list: Sequence[int],
    c_list: Sequence[int],
    k: int,
) -> float:
    """Average pass@k over problems (each problem has its own n, c)."""
    if len(n_list) != len(c_list):
        raise ValueError("n_list and c_list must have the same length")
    if not n_list:
        return 0.0
    vals = [pass_at_k(int(n), int(c), k) for n, c in zip(n_list, c_list)]
    return float(np.mean(vals))


def mean_pass_at_ks(
    n_list: Sequence[int],
    c_list: Sequence[int],
    ks: Iterable[int],
) -> dict[str, float]:
    """Return {'pass@1': ..., 'pass@10': ..., ...} averaged over problems."""
    return {f"pass@{k}": mean_pass_at_k(n_list, c_list, int(k)) for k in ks}


def code_eval_reference_string(reference: dict) -> str:
    """
    Pack our MarkLLM-style reference dict into a code_eval reference string
    matching code-watermark get_reference for HumanEval / MBPP.
    """
    mode = reference.get("eval_mode", "humaneval_check")
    if mode == "humaneval_check":
        return "\n" + reference["test"] + "\n" + f"check({reference['entry_point']})"
    if mode == "mbpp_asserts":
        return reference["test"]
    if mode == "humanevalpack":
        # OctoPack / code-watermark get_reference: tests already include check().
        return "\n" + reference["test"]
    raise ValueError(
        f"code_eval reference packing not supported for eval_mode={mode!r}. "
        "Use HumanEval or MBPP for official Pass@k in this pass."
    )


def assemble_program(reference: dict, completion: str) -> str:
    """Build the executable program for Pass@k from a cached completion.

    HumanEval/MBPP: ``full_program_from_completion`` (newline-safe join).
    HumanEvalPack: ``task.rstrip() + completion`` (code-watermark synthesize).
    DS-1000: ``task + completion.strip()`` for display only; Pass@k grading calls
    ``problem.test(completion)`` (HKUNLP inserts at ``[insert]`` in code_context).
    """
    mode = reference.get("eval_mode", "humaneval_check")
    task = reference.get("task", "")
    if mode == "humanevalpack":
        if task and completion.startswith(task):
            return completion
        return (task or "").rstrip() + completion
    if mode == "ds1000_harness":
        if task and completion.startswith(task):
            return completion
        return f"{task}{completion.strip()}"
    return full_program_from_completion(reference, completion)


def full_program_from_completion(reference: dict, completion: str) -> str:
    """
    Build full program for code_eval: judger task (signature/prompt body) + completion.

    For HumanEval/MBPP, references['task'] is the generation prompt (or few-shot
    prompt for MBPP). Matches PassOrNotJudger: always insert a newline between
    prompt and body when neither side already provides one (HumanEval prompts
    often end with a closing ``\"\"\"`` with no trailing newline; postprocess may
    also strip a leading newline from the completion).
    """
    task = reference.get("task", "")
    # Avoid double-prepending if completion already includes the task prefix.
    if task and completion.startswith(task):
        return completion
    if not task:
        return completion
    if task.endswith("\n") or completion.startswith("\n"):
        return task + completion
    return task + "\n" + completion
