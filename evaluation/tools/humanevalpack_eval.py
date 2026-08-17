# Copyright 2024–2025 evaluate-code-watermark.
#
# HumanEvalPack OctoPack helpers, aligned with
# code-watermark/lm_eval/tasks/humanevalpack.py process_results.

from __future__ import annotations

from typing import List, Sequence

HUMANEVALPACK_LANGUAGES = ("cpp", "java", "js")

LANGUAGE_TO_TIMEOUT = {
    "python": 10,
    "cpp": 60,
    "js": 10,
    "java": 10,
}

LANGUAGE_TO_NUM_WORKERS = {
    "python": 4,
    "cpp": 4,
    "js": 4,
    "java": 1,
}

# code-watermark IMPORT_HELPER["cpp"]
IMPORT_HELPER_CPP = [
    "using namespace std;",
    "#include<stdlib.h>",
    "#include<algorithm>",
    "#include<cmath>",
    "#include<math.h>",
    "#include<numeric>",
    "#include<stdio.h>",
    "#include<vector>",
    "#include<set>",
    "#include<map>",
    "#include<queue>",
    "#include<stack>",
    "#include<list>",
    "#include<deque>",
    "#include<boost/any.hpp>",
    "#include<string>",
    "#include<climits>",
    "#include<cstring>",
    "#include<iostream>",
    "#include<sstream>",
    "#include<fstream>",
]


def octopack_language(language: str) -> str:
    lang = (language or "").strip().lower()
    if lang == "js":
        return "javascript"
    return lang


def prepare_octopack_programs(programs: Sequence[str], language: str) -> List[str]:
    """Apply code-watermark language-specific tweaks before OctoPack."""
    lang = (language or "").strip().lower()
    if lang == "cpp":
        imports = "\n".join(IMPORT_HELPER_CPP)
        return [(imports + "\n" + g.split("int main")[0]).strip() for g in programs]
    if lang == "java":
        return [g.replace("public class Main {\n    }", "").strip() for g in programs]
    return list(programs)


def prepare_octopack_predictions(
    predictions: Sequence[Sequence[str]], language: str
) -> List[List[str]]:
    return [prepare_octopack_programs(row, language) for row in predictions]
