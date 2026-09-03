# Copyright 2024–2025 evaluate-code-watermark.
#
# Code-benchmark stop strings and postprocess, aligned with code-watermark
# (lm_eval/tasks/humaneval.py, mbpp.py + EndOfFunctionCriteria).

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterable, List, Optional, Sequence

from transformers import StoppingCriteria, StoppingCriteriaList

from utils.transformers_config import decode_vocab_size

PROMPT_MODE_COMPLETION = "completion"
PROMPT_MODE_INSTRUCT = "instruct"
PROMPT_MODES = (PROMPT_MODE_COMPLETION, PROMPT_MODE_INSTRUCT)

# Exact lists from code-watermark lm_eval/tasks/{humaneval,mbpp}.py
HUMANEVAL_STOP_WORDS = [
    "\nclass",
    "\ndef",
    "\n#",
    "\n@",
    "\nprint",
    "\nif",
    "\n```",
    "<file_sep>",
]

# Extra top-level continuations StarCoder often emits after a body (not in
# code-watermark, but safe for HumanEval where the completion is indented).
HUMANEVAL_STOP_WORDS_EXTRA = [
    "\nfrom ",
    "\nimport ",
    "\npytest.",
]

MBPP_STOP_WORDS = [
    "\nclass",
    "\nassert",
    '\n"""',
    "\nprint",
    "\nif",
    "\n<|/",
]

# code-watermark lm_eval/tasks/ds1000.py
DS1000_STOP_WORDS = [
    "</code>",
    "# SOLUTION END",
]
DS1000_SOLUTION_PREFIXES = [
    "BEGIN SOLUTION\n<code>",
    "# SOLUTION START",
]

# code-watermark LANGUAGE_TO_STOP_WORDS (CodeGeeX / MultiPL-E). cpp/js have
# no string stops; truncation is brace-based remove_last_block. Java also
# stops at a demo harness: gold is method body + class closer only; tests
# live in a separate ``public class Main``.
HUMANEVALPACK_LANGUAGES = ("cpp", "java", "js")
JAVA_HARNESS_STOPS = [
    "public static void main",
    "public class Main",
]
HUMANEVALPACK_STOP_WORDS = {
    "python": list(HUMANEVAL_STOP_WORDS),
    "cpp": [],
    "java": list(JAVA_HARNESS_STOPS),
    "js": [],
}

_DATASET_STOP_WORDS = {
    "humaneval": HUMANEVAL_STOP_WORDS + HUMANEVAL_STOP_WORDS_EXTRA,
    "mbpp": MBPP_STOP_WORDS,
    "ds1000": DS1000_STOP_WORDS,
}


def normalize_dataset_name(dataset_name: str) -> str:
    key = dataset_name.lower().replace("-", "").replace("_", "")
    if key in ("humaneval",):
        return "humaneval"
    if key in ("mbpp",):
        return "mbpp"
    if key.startswith("humanevalpack"):
        return "humanevalpack"
    if key.startswith("ds1000"):
        return "ds1000"
    return key


def stop_words_for(dataset_name: str, language: Optional[str] = None) -> List[str]:
    """Return stop strings for the dataset (and HumanEvalPack language), or []."""
    name = normalize_dataset_name(dataset_name)
    if name == "humanevalpack":
        lang = (language or "").strip().lower()
        return list(HUMANEVALPACK_STOP_WORDS.get(lang, []))
    return list(_DATASET_STOP_WORDS.get(name, []))


def format_generation_prompt(tokenizer, prompt: str, prompt_mode: str = PROMPT_MODE_COMPLETION) -> str:
    """Prepare the string passed to ``generate_*_text``.

    ``completion``: dataset prompt as-is (StarCoder-style fill-in).
    ``instruct``: tokenizer chat template, dataset prompt as the user turn,
    ``add_generation_prompt=True``. Applied once here so watermark methods
    stay mode-agnostic.
    """
    mode = (prompt_mode or PROMPT_MODE_COMPLETION).strip().lower()
    if mode == PROMPT_MODE_COMPLETION:
        return prompt
    if mode != PROMPT_MODE_INSTRUCT:
        raise ValueError(
            f"Unknown prompt_mode={prompt_mode!r}; use one of {PROMPT_MODES}"
        )
    if tokenizer is None:
        raise ValueError("instruct prompt_mode requires a tokenizer")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "Tokenizer has no chat_template; use --prompt_mode completion "
            "or a chat/instruct model."
        )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def decoded_prompt_prefix(tokenizer, prompt: str) -> str:
    """How ``generate()`` decodes the prompt after ``skip_special_tokens=True``.

    Chat templates put special tokens in the string; MarkLLM generate then
    drops them, so TruncateTask must strip this decoded prefix, not the
    raw template string.
    """
    encoded = tokenizer(prompt, add_special_tokens=True)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return tokenizer.decode(ids, skip_special_tokens=True)


def stop_at_stop_token(completion: str, stop_words: Sequence[str]) -> str:
    """Keep the prefix of ``completion`` before the first stop string.

    Same algorithm as code-watermark ``HumanEval._stop_at_stop_token``.
    """
    min_stop = len(completion)
    for stop in stop_words:
        idx = completion.find(stop)
        if idx != -1 and idx < min_stop:
            min_stop = idx
    return completion[:min_stop]


def first_block(completion: str, stop_words: Sequence[str]) -> str:
    """Keep text before the first stop regex alternative (MBPP-style).

    Same idea as code-watermark ``MBPP.first_block``.
    """
    if not stop_words:
        return completion.rstrip()
    pattern = "|".join(re.escape(s) for s in stop_words)
    return re.split(pattern, completion)[0].rstrip()


def strip_ds1000_solution_prefix(completion: str) -> str:
    """Drop DS-1000 ``BEGIN SOLUTION`` / ``# SOLUTION START`` markers."""
    text = completion
    for start in DS1000_SOLUTION_PREFIXES:
        text = text.split(start, 1)[-1]
    return text


def _strip_java_harness(code: str) -> str:
    """Drop a generated ``main`` / ``public class Main`` (not part of gold)."""
    cut = len(code)
    for stop in JAVA_HARNESS_STOPS:
        idx = code.find(stop)
        if idx != -1 and idx < cut:
            cut = idx
    return code[:cut].rstrip()


def _java_remaining_brackets(code: str) -> int:
    """Open braces still owed, given the prompt already opened class + method."""
    return 2 + code.count("{") - code.count("}")


def remove_last_block(code: str, language: str, stop_words: Optional[Sequence[str]] = None) -> str:
    """Truncate at stop strings, then the first closed ``{…}`` chain.

    Adapted from code-watermark ``HumanEvalPackGenerative.remove_last_block``
    (CodeGeeX). Java starts with ``open_brackets=2`` (class + method).
    Unlike CodeGeeX, Java always strips ``public static void main`` /
    ``public class Main`` *before* brace matching, including when the class
    closer is present — otherwise a demo ``main`` between the method and
    class closers is kept and can fail OctoPack compile.
    """
    text = code
    for w in stop_words or []:
        idx = text.find(w)
        if idx != -1:
            text = text[:idx]

    lang = (language or "").strip().lower()
    if lang == "python":
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if len(line.strip()) > 0 and line[0] not in " \t":
                return "\n".join(lines[:i])
        return text
    if lang not in ("java", "js", "go", "cpp", "rust"):
        return text

    if lang == "java":
        text = _strip_java_harness(text)

    open_brackets = 2 if lang == "java" else 1
    cut = False
    for i, ch in enumerate(text):
        if ch == "{":
            open_brackets += 1
        elif ch == "}":
            open_brackets -= 1
        if open_brackets == 0:
            text = text[: i + 1]
            cut = True
            break
    if not cut:
        if lang == "java":
            remaining = _java_remaining_brackets(text)
            if remaining == 1:
                text = text.rstrip() + "\n}"
            elif "}" in text:
                text = text[: text.rfind("}")] + "}"
                if _java_remaining_brackets(text) == 1:
                    text = text.rstrip() + "\n}"
            else:
                text = text.rstrip() + "\n    }"
        elif "}" in text:
            text = text[: text.rfind("}")] + "}"
    return text


def truncate_at_dedent(completion: str) -> str:
    """HumanEval-only: cut before the next column-0 line after an indented body.

    Completions are function *bodies* (indented). Anything that later starts at
    column 0 (``from …``, ``def …`` missed by stops, etc.) is over-generation.
    Does not apply to MBPP, where solutions often begin with ``def`` at column 0.
    """
    lines = completion.splitlines(keepends=True)
    seen_indent = False
    out: List[str] = []
    for line in lines:
        if not line.strip():
            out.append(line)
            continue
        if line[0] in " \t":
            seen_indent = True
            out.append(line)
            continue
        # Non-empty, column 0.
        if seen_indent:
            break
        out.append(line)
    return "".join(out)


def postprocess_completion(
    completion: str,
    dataset_name: str,
    language: Optional[str] = None,
) -> str:
    """
    Truncate a prompt-stripped completion at dataset stop words.

    HumanEval (code-watermark): ``_stop_at_stop_token``, then drop column-0
    tail after an indented body.
    MBPP (code-watermark): ``first_block`` via stop-word regex split.
    HumanEvalPack cpp/java/js: brace-based ``remove_last_block``. Java also
    strips ``public static void main`` / ``public class Main`` (demo harness;
    gold is method + class closer only).
    DS-1000: drop SOLUTION prefixes, then split on ``</code>`` / ``# SOLUTION END``.
    Other datasets: return completion unchanged.
    """
    name = normalize_dataset_name(dataset_name)
    stops = stop_words_for(name, language=language)
    if not completion:
        return completion
    if name == "mbpp":
        return first_block(completion, stops) if stops else completion.rstrip()
    if name == "humaneval":
        text = stop_at_stop_token(completion, stops) if stops else completion
        return truncate_at_dedent(text)
    if name == "humanevalpack":
        lang = (language or "").strip().lower()
        text = stop_at_stop_token(completion, stops) if stops else completion
        if lang in HUMANEVALPACK_LANGUAGES or lang in ("go", "rust"):
            return remove_last_block(text, lang, stop_words=stops)
        if lang == "python":
            return truncate_at_dedent(text)
        return text
    if name == "ds1000":
        text = strip_ds1000_solution_prefix(completion)
        for stop in stops:
            text = text.split(stop)[0]
        return text.strip()
    return completion


class EndOfFunctionCriteria(StoppingCriteria):
    """Stop when every sequence in the batch contains a stop string after the prompt."""

    def __init__(self, start_length: int, eof_strings: Iterable[str], tokenizer) -> None:
        self.start_length = start_length
        self.eof_strings = list(eof_strings)
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        gen_ids = input_ids[:, self.start_length :]
        cutoff = decode_vocab_size(self.tokenizer)
        if cutoff is not None:
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = 0
            gen_ids = gen_ids.masked_fill(gen_ids >= cutoff, pad_id)
        decoded = self.tokenizer.batch_decode(gen_ids)
        return all(
            any(stop in text for stop in self.eof_strings) for text in decoded
        )


def build_stopping_criteria(
    tokenizer,
    prompt: str,
    dataset_name: str,
    *,
    language: Optional[str] = None,
    add_special_tokens: bool = True,
) -> Optional[StoppingCriteriaList]:
    """Build HF stopping criteria for ``prompt`` + dataset, or None if no stops."""
    stops = stop_words_for(dataset_name, language=language)
    name = normalize_dataset_name(dataset_name)
    eof = list(stops)
    if getattr(tokenizer, "eos_token", None):
        if eof or name in ("humanevalpack", "ds1000", "humaneval", "mbpp"):
            eof.append(tokenizer.eos_token)
    if not eof:
        return None
    prompt_len = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=add_special_tokens
    )["input_ids"].shape[-1]
    return StoppingCriteriaList(
        [EndOfFunctionCriteria(prompt_len, eof, tokenizer)]
    )


@contextmanager
def watermark_code_stopping(
    watermark, prompt: str, dataset_name: str, language: Optional[str] = None
):
    """
    Temporarily install dataset stop criteria on ``watermark.config.gen_kwargs``.

    Applies to HF ``generate`` paths (KGW/SWEET/SynthID/Unbiased/…). Custom-loop
    methods (EXPEdit/ITSEdit) ignore this; use ``postprocess_completion`` instead.
    """
    gen_kwargs = getattr(getattr(watermark, "config", None), "gen_kwargs", None)
    tokenizer = getattr(getattr(watermark, "config", None), "generation_tokenizer", None)
    if gen_kwargs is None or tokenizer is None:
        yield
        return

    criteria = build_stopping_criteria(
        tokenizer, prompt, dataset_name, language=language
    )
    if criteria is None:
        yield
        return

    previous = gen_kwargs.get("stopping_criteria")
    gen_kwargs["stopping_criteria"] = criteria
    try:
        yield
    finally:
        if previous is None:
            gen_kwargs.pop("stopping_criteria", None)
        else:
            gen_kwargs["stopping_criteria"] = previous
