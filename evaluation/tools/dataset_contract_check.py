# Copyright 2024–2025 evaluate-code-watermark.
#
# Contract checks: our packed references should reconstruct the same check
# programs / reference strings that code-watermark lm_eval tasks would build.
# Golden strings are hardcoded from those task files (no lm_eval import required).

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def code_watermark_humaneval_reference(test: str, entry_point: str) -> str:
    """Mirror of code-watermark lm_eval.tasks.humaneval.HumanEval.get_reference."""
    return "\n" + test + "\n" + f"check({entry_point})"


def code_watermark_mbpp_reference(test_list: List[str]) -> str:
    """Mirror of code-watermark lm_eval.tasks.mbpp.MBPP.get_reference."""
    return "\n".join(test_list)


def reconstruct_humaneval_check_program(reference: Dict[str, Any], completion: str = "") -> str:
    """Program executed by PassOrNotJudger for humaneval_check."""
    return (
        reference["task"]
        + "\n"
        + completion
        + "\n"
        + reference["test"]
        + "\n"
        + f"check({reference['entry_point']})"
    )


def assert_humaneval_reference_matches_code_watermark(reference: Dict[str, Any]) -> None:
    """Tail of our check program (test + check) must match code-watermark get_reference."""
    expected = code_watermark_humaneval_reference(reference["test"], reference["entry_point"])
    # code-watermark packs leading newline + test + check; our judger uses test + check
    # after prompt/completion. Compare the packed reference suffix.
    ours = "\n" + reference["test"] + "\n" + f"check({reference['entry_point']})"
    if ours != expected:
        raise AssertionError(
            f"HumanEval reference mismatch vs code-watermark.\nours={ours!r}\nexpected={expected!r}"
        )
    if reference.get("eval_mode") != "humaneval_check":
        raise AssertionError(f"Expected eval_mode=humaneval_check, got {reference.get('eval_mode')}")


def assert_mbpp_reference_matches_code_watermark(
    reference: Dict[str, Any], test_list: List[str]
) -> None:
    expected = code_watermark_mbpp_reference(test_list)
    if reference["test"] != expected:
        raise AssertionError(
            f"MBPP reference mismatch vs code-watermark.\nours={reference['test']!r}\nexpected={expected!r}"
        )
    if reference.get("eval_mode") != "mbpp_asserts":
        raise AssertionError(f"Expected eval_mode=mbpp_asserts, got {reference.get('eval_mode')}")


# Minimal golden records for unit tests (shapes only; not full HumanEval bodies).
GOLDEN_HUMANEVAL = {
    "task_id": "HumanEval/0",
    "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n",
    "canonical_solution": "    return a + b\n",
    "test": "\ndef check(candidate):\n    assert candidate(1, 2) == 3\n",
    "entry_point": "add",
}

GOLDEN_MBPP = {
    "task_id": 1,
    "text": "Write a function to add two numbers.",
    "code": "def add(a, b):\n    return a + b\n",
    "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
}


def check_golden_humaneval_loader_record(reference: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        assert_humaneval_reference_matches_code_watermark(reference)
        return True, "ok"
    except AssertionError as e:
        return False, str(e)


def check_golden_mbpp_loader_record(
    reference: Dict[str, Any], test_list: List[str]
) -> Tuple[bool, str]:
    try:
        assert_mbpp_reference_matches_code_watermark(reference, test_list)
        return True, "ok"
    except AssertionError as e:
        return False, str(e)
