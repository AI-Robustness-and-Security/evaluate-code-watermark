# Copyright 2024–2025 evaluate-code-watermark.
#
# Human-written reference solutions used as detection negatives.
#
# code-watermark (SWEET line of work) scores the dataset's reference solution as
# the human-written class: prompt + "\n" + solution, with the prompt tokens cut
# off before detection, so only the solution itself is scored. Our detectors
# already score the completion without its prompt, so the human text here is the
# solution alone:
#
#   HumanEval      canonical_solution (function body)
#   MBPP           code (full function)
#   DS-1000        reference_code
#   HumanEvalPack  canonical_solution (body + closing braces), read from
#                  dataset/humanevalpack/<language>.jsonl because the generation
#                  cache does not keep it
#
# Solutions are used verbatim, like code-watermark: no stop-word truncation.

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

_ROOT = Path(__file__).resolve().parents[2]
_HEP_DIR = _ROOT / "dataset" / "humanevalpack"
_CACHED_FIELDS = ("canonical_solution", "solution", "reference_code")


@lru_cache(maxsize=None)
def _humanevalpack_solutions(language: str) -> Dict[str, str]:
    path = _HEP_DIR / f"{language}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"HumanEvalPack {language!r} reference solutions not found at {path}."
        )
    solutions = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                solutions[str(row["task_id"])] = row["canonical_solution"]
    return solutions


def human_reference(task: dict, language: Optional[str] = None) -> Optional[str]:
    """The human-written solution for one cached task, or None if there is none."""
    reference = task.get("reference") or {}
    for field in _CACHED_FIELDS:
        text = reference.get(field)
        if text:
            return text
    lang = (language or reference.get("language") or "").strip().lower()
    if lang in ("cpp", "java", "js"):
        return _humanevalpack_solutions(lang).get(str(task.get("task_id")))
    return None
