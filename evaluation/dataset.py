# Copyright 2024 THU-BPM MarkLLM / evaluate-code-watermark.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ===========================================
# dataset.py
# Description: Dataset classes for evaluation
#
# Code-benchmark loaders keep MarkLLM-style prompts/references lists but pack
# fields for Pass@k judging. Field contracts follow code-watermark/lm_eval tasks
# (humaneval, mbpp, ds1000, humanevalpack) as the correctness oracle.
# ===========================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


# eval_mode values consumed by PassOrNotJudger / CodeCorrectnessJudger
EVAL_HUMANEVAL_CHECK = "humaneval_check"
EVAL_MBPP_ASSERTS = "mbpp_asserts"
EVAL_DS1000_HARNESS = "ds1000_harness"
EVAL_HUMANEVALPACK = "humanevalpack"


class BaseDataset:
    """Base class for dataset."""

    def __init__(self, max_samples: int = 200):
        self.max_samples = max_samples
        self.prompts = []
        self.natural_texts = []
        self.references = []

    @property
    def prompt_nums(self):
        return len(self.prompts)

    @property
    def natural_text_nums(self):
        return len(self.natural_texts)

    @property
    def reference_nums(self):
        return len(self.references)

    def get_prompt(self, index):
        return self.prompts[index]

    def get_natural_text(self, index):
        return self.natural_texts[index]

    def get_reference(self, index):
        return self.references[index]

    def load_data(self):
        pass


def _require_local_file(data_source: str, dataset_name: str, download_hint: str) -> Path:
    path = Path(data_source)
    if not path.is_file():
        raise FileNotFoundError(
            f"{dataset_name} data not found at '{data_source}'. "
            f"Place a JSON/JSONL file there, or obtain the corpus as described in the README. "
            f"Hint: {download_hint}"
        )
    return path


def _iter_json_or_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    if path.suffix == ".json" and text.startswith("["):
        for item in json.loads(text):
            yield item
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _maybe_load_hf(path: str, loader_fn, cache_path: Path) -> Path:
    """If local file missing and loader_fn provided, download once to cache_path."""
    p = Path(path)
    if p.is_file():
        return p
    if loader_fn is None:
        return p
    records = loader_fn()
    _write_jsonl(cache_path, records)
    return cache_path


class C4Dataset(BaseDataset):
    """Dataset class for C4 dataset (smoke tests / MarkLLM examples)."""

    def __init__(self, data_source: str, max_samples: int = 200):
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()

    def load_data(self):
        with open(self.data_source, "r") as f:
            lines = f.readlines()
        for line in lines[: self.max_samples]:
            item = json.loads(line)
            self.prompts.append(item["prompt"])
            self.natural_texts.append(item["natural_text"])


class HumanEvalDataset(BaseDataset):
    """
    HumanEval loader.

    Expected raw fields (OpenAI HumanEval / HF openai_humaneval):
      task_id, prompt, canonical_solution, test, entry_point

    code-watermark reference string:
      "\\n" + test + "\\n" + f"check({entry_point})"
    We keep test/entry_point split for PassOrNotJudger (eval_mode=humaneval_check).
    """

    DEFAULT_PATH = "dataset/human_eval/test.jsonl"
    HF_PATH = "openai_humaneval"

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        from_huggingface: bool = False,
        strip_prompt: bool = True,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.from_huggingface = from_huggingface
        self.strip_prompt = strip_prompt
        self.load_data()

    def _download_hf(self) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset(self.HF_PATH, split="test")
        return [dict(row) for row in ds]

    def load_data(self):
        path = Path(self.data_source)
        if self.from_huggingface and not path.is_file():
            path = _maybe_load_hf(
                self.data_source,
                self._download_hf,
                Path(self.DEFAULT_PATH),
            )
        path = _require_local_file(
            str(path),
            "HumanEval",
            "bundled under dataset/human_eval/test.jsonl or use from_huggingface=True",
        )

        for i, item in enumerate(_iter_json_or_jsonl(path)):
            if i >= self.max_samples:
                break
            prompt = item["prompt"]
            if self.strip_prompt:
                prompt = prompt.strip()
            # MarkLLM-style doctest trim (optional; keeps signature + docstring start)
            sections = prompt.split(">>>")
            prompt = sections[0]
            if len(sections) > 1:
                prompt += '"""'

            self.prompts.append(prompt)
            self.references.append(
                {
                    "task": prompt,
                    "test": item["test"],
                    "entry_point": item["entry_point"],
                    "task_id": item.get("task_id"),
                    "canonical_solution": item.get("canonical_solution"),
                    "eval_mode": EVAL_HUMANEVAL_CHECK,
                }
            )


class MBPPDataset(BaseDataset):
    """
    MBPP loader.

    Expected raw fields (HF mbpp / sanitized):
      task_id, text, code, test_list (list of assert strings)

    code-watermark:
      get_prompt → few-shot InCoder-style docstring + tests (optional here)
      get_reference → "\\n".join(test_list)  # NO check(fn)

    eval_mode=mbpp_asserts — judger appends asserts only.
    """

    DEFAULT_PATH = "dataset/mbpp/mbpp.jsonl"
    HF_PATH = "mbpp"
    HF_NAME = "sanitized"

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        from_huggingface: bool = False,
        few_shot: bool = False,
        few_shot_k: int = 3,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.from_huggingface = from_huggingface
        self.few_shot = few_shot
        self.few_shot_k = few_shot_k
        self._train_rows: List[Dict[str, Any]] = []
        self.load_data()

    def _download_hf(self) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        try:
            ds = load_dataset(self.HF_PATH, self.HF_NAME)
        except Exception:
            ds = load_dataset(self.HF_PATH)
        test = ds["test"] if "test" in ds else ds[list(ds.keys())[0]]
        if "train" in ds:
            self._train_rows = [dict(r) for r in ds["train"]]
        return [dict(row) for row in test]

    def _build_zeroshot_prompt(self, item: Dict[str, Any]) -> str:
        text = item.get("text") or item.get("prompt") or item.get("description") or ""
        test_list = item.get("test_list") or []
        if isinstance(test_list, str):
            tests_block = test_list
        else:
            tests_block = "\n".join(test_list)
        return (
            f'"""\n{text} Your code should satisfy these tests:\n'
            f'{tests_block}\n"""\n'
        )

    def _build_fewshot_prompt(self, item: Dict[str, Any], index: int) -> str:
        """Approximate code-watermark InCoder few-shot MBPP prompt (no torch RNG)."""
        import random

        rng = random.Random(item.get("task_id", index))
        prompt = ""
        if self._train_rows and self.few_shot_k > 0:
            k = min(self.few_shot_k, len(self._train_rows))
            shots = rng.sample(self._train_rows, k)
            for train_data in shots:
                prompt += f'"""\n{train_data["text"]} Your code should satisfy these tests:\n'
                prompt += "\n".join(train_data["test_list"]) + '\n"""\n'
                prompt += train_data["code"] + "\n"
        prompt += self._build_zeroshot_prompt(item)
        return prompt

    def load_data(self):
        path = Path(self.data_source)
        if self.from_huggingface:
            path = _maybe_load_hf(self.data_source, self._download_hf, Path(self.DEFAULT_PATH))
        path = _require_local_file(
            str(path),
            "MBPP",
            "download mbpp (sanitized) into dataset/mbpp/ or use from_huggingface=True",
        )

        for i, item in enumerate(_iter_json_or_jsonl(path)):
            if i >= self.max_samples:
                break
            if self.few_shot:
                prompt = self._build_fewshot_prompt(item, i)
            else:
                # Prefer explicit prompt field if present; else zero-shot InCoder-style
                prompt = item.get("prompt")
                if prompt is None:
                    prompt = self._build_zeroshot_prompt(item)

            test_list = item.get("test_list")
            if test_list is None and "test" in item:
                test = item["test"]
            elif isinstance(test_list, list):
                test = "\n".join(test_list)
            elif test_list is not None:
                test = str(test_list)
            else:
                raise KeyError(f"MBPP record missing test/test_list: keys={list(item.keys())}")

            self.prompts.append(prompt)
            self.references.append(
                {
                    "task": prompt,
                    "test": test,
                    "entry_point": item.get("entry_point") or item.get("func_name") or "task",
                    "task_id": item.get("task_id") or item.get("id"),
                    "solution": item.get("code"),
                    "eval_mode": EVAL_MBPP_ASSERTS,
                }
            )


class DS1000Dataset(BaseDataset):
    """
    DS-1000 loader (completion mode first).

    Expected fields (varies by export): prompt, reference_code, library/metadata,
    optional test / code_context.

    code-watermark grades via problem.test(generation), not exec+check.
    eval_mode=ds1000_harness — judger is a stub until the HKUNLP harness is wired.
    """

    DEFAULT_PATH = "dataset/ds1000/ds1000.jsonl"
    HF_PATH = "xlangai/DS-1000"

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        library: Optional[str] = None,
        from_huggingface: bool = False,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.library = library
        self.from_huggingface = from_huggingface
        self.load_data()

    def _download_hf(self) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset(self.HF_PATH)
        split = ds["test"] if "test" in ds else ds[list(ds.keys())[0]]
        return [dict(row) for row in split]

    def load_data(self):
        path = Path(self.data_source)
        if self.from_huggingface:
            path = _maybe_load_hf(self.data_source, self._download_hf, Path(self.DEFAULT_PATH))
        path = _require_local_file(
            str(path),
            "DS-1000",
            "download xlangai/DS-1000 into dataset/ds1000/ or use from_huggingface=True",
        )
        count = 0
        for item in _iter_json_or_jsonl(path):
            if count >= self.max_samples:
                break
            meta = item.get("metadata") or {}
            lib = item.get("library") or meta.get("library") or meta.get("lib")
            if self.library is not None and lib is not None:
                if str(lib).lower() != str(self.library).lower():
                    continue

            prompt = item.get("prompt") or item.get("problem") or item.get("code_context")
            if prompt is None:
                raise KeyError(f"DS-1000 record missing prompt field: keys={list(item.keys())}")

            reference_code = item.get("reference_code") or item.get("reference") or ""
            test = item.get("test") or item.get("test_code") or ""
            self.prompts.append(prompt)
            self.references.append(
                {
                    "task": prompt,
                    "test": test,
                    "entry_point": item.get("entry_point") or meta.get("entry_point") or "solution",
                    "task_id": item.get("task_id") or item.get("id") or meta.get("problem_id"),
                    "library": lib,
                    "reference_code": reference_code,
                    "eval_mode": EVAL_DS1000_HARNESS,
                }
            )
            count += 1


class HumanEvalPackDataset(BaseDataset):
    """
    HumanEvalPack loader (Python first; multi-language sandboxes later).

    Expected HF fields (bigcode/humanevalpack): prompt, declaration,
    canonical_solution, test (often already includes check(...)), entry_point,
    language / config name.

    code-watermark get_reference → "\\n" + test  (check inside test).
    eval_mode=humanevalpack — do not double-append check().
    """

    DEFAULT_PATH = "dataset/humanevalpack/humanevalpack.jsonl"
    HF_PATH = "bigcode/humanevalpack"

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        language: Optional[str] = None,
        from_huggingface: bool = False,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.language = language
        self.from_huggingface = from_huggingface
        self.load_data()

    def _download_hf(self) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        lang = self.language or "python"
        ds = load_dataset(self.HF_PATH, lang)
        split = ds["test"] if "test" in ds else ds[list(ds.keys())[0]]
        rows = []
        for row in split:
            item = dict(row)
            item.setdefault("language", lang)
            rows.append(item)
        return rows

    def load_data(self):
        path = Path(self.data_source)
        if self.from_huggingface:
            path = _maybe_load_hf(
                self.data_source, self._download_hf, Path(self.DEFAULT_PATH)
            )
        path = _require_local_file(
            str(path),
            "HumanEvalPack",
            "download bigcode/humanevalpack into dataset/humanevalpack/ "
            "or use from_huggingface=True",
        )
        count = 0
        for item in _iter_json_or_jsonl(path):
            if count >= self.max_samples:
                break
            lang = item.get("language") or item.get("lang")
            if self.language is not None and lang is not None:
                if str(lang).lower() != str(self.language).lower():
                    continue

            prompt = item.get("prompt") or item.get("declaration")
            if prompt is None:
                raise KeyError(
                    f"HumanEvalPack record missing prompt field: keys={list(item.keys())}"
                )

            test = item.get("test") or item.get("tests") or ""
            entry_point = item.get("entry_point") or "solution"
            self.prompts.append(prompt)
            self.references.append(
                {
                    "task": prompt,
                    "test": test,
                    "entry_point": entry_point,
                    "task_id": item.get("task_id") or item.get("name") or item.get("id"),
                    "language": lang,
                    "eval_mode": EVAL_HUMANEVALPACK,
                }
            )
            count += 1


if __name__ == "__main__":
    d1 = C4Dataset("dataset/c4/processed_c4.json", max_samples=100)
    print(f"C4: {d1.prompt_nums} prompts")
    d2 = HumanEvalDataset("dataset/human_eval/test.jsonl", max_samples=100)
    print(f"HumanEval: {d2.prompt_nums} prompts, {d2.reference_nums} references")
    print(f"  eval_mode={d2.get_reference(0)['eval_mode']}")
