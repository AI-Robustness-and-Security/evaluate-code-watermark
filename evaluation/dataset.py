# Copyright 2024 THU-BPM MarkLLM.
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
# ===========================================

import json
from pathlib import Path
from typing import Optional


class BaseDataset:
    """Base class for dataset."""

    def __init__(self, max_samples: int = 200):
        """
        Initialize the dataset.
        
        Parameters:
            max_samples (int): Maximum number of samples to load. Default is 200.
        """
        self.max_samples = max_samples
        self.prompts = []
        self.natural_texts = []
        self.references = []

    @property
    def prompt_nums(self):
        """Return the number of prompts."""
        return len(self.prompts)

    @property
    def natural_text_nums(self):
        """Return the number of natural texts."""
        return len(self.natural_texts)

    @property
    def reference_nums(self):
        """Return the number of references."""
        return len(self.references)

    def get_prompt(self, index):
        """Return the prompt at the specified index."""
        return self.prompts[index]

    def get_natural_text(self, index):
        """Return the natural text at the specified index."""
        return self.natural_texts[index]

    def get_reference(self, index):
        """Return the reference at the specified index."""
        return self.references[index]

    def load_data(self):
        """Load and process data to populate prompts, natural_texts, and references."""
        pass


def _require_local_file(data_source: str, dataset_name: str, download_hint: str) -> Path:
    """Raise a clear error if a local dataset file is missing."""
    path = Path(data_source)
    if not path.is_file():
        raise FileNotFoundError(
            f"{dataset_name} data not found at '{data_source}'. "
            f"Place a JSON/JSONL file there, or obtain the corpus as described in the README. "
            f"Hint: {download_hint}"
        )
    return path


def _iter_json_or_jsonl(path: Path):
    """Yield records from a JSON array or JSONL file."""
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return
    if path.suffix == '.json' and text.startswith('['):
        for item in json.loads(text):
            yield item
        return
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


class C4Dataset(BaseDataset):
    """Dataset class for C4 dataset (smoke tests / MarkLLM examples)."""

    def __init__(self, data_source: str, max_samples: int = 200):
        """
            Initialize the C4 dataset.

            Parameters:
                data_source (str): The path to the C4 dataset file.
        """
        super().__init__(max_samples)
        self.data_source = data_source
        self.load_data()
    
    def load_data(self):
        """Load data from the C4 dataset file."""
        with open(self.data_source, 'r') as f:
           lines = f.readlines()
        for line in lines[:self.max_samples]:
            item = json.loads(line)
            self.prompts.append(item['prompt'])
            self.natural_texts.append(item['natural_text'])


class HumanEvalDataset(BaseDataset):
    """Dataset class for HumanEval (code prompts + unit tests for Pass@k)."""

    DEFAULT_PATH = 'dataset/human_eval/test.jsonl'

    def __init__(self, data_source: Optional[str] = None, max_samples: int = 200) -> None:
        """
            Initialize the HumanEval dataset.

            Parameters:
                data_source (str): Path to HumanEval JSONL. Defaults to dataset/human_eval/test.jsonl.
                max_samples (int): Maximum number of samples to load.
        """
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.load_data()
    
    def load_data(self):
        """Load data from the HumanEval dataset file."""
        path = _require_local_file(
            self.data_source,
            'HumanEval',
            'bundled under dataset/human_eval/test.jsonl',
        )
        for i, item in enumerate(_iter_json_or_jsonl(path)):
            if i >= self.max_samples:
                break
            prompt = item['prompt']
            sections = prompt.split('>>>')
            prompt = sections[0]
            if len(sections) > 1:
                prompt += '\"\"\"'

            self.prompts.append(prompt)
            self.references.append({
                'task': prompt,
                'test': item['test'],
                'entry_point': item['entry_point'],
                'task_id': item.get('task_id'),
            })


class MBPPDataset(BaseDataset):
    """
    MBPP code benchmark loader.

    Expects a local JSON/JSONL under dataset/mbpp/ (or a provided path) with fields such as
    `text`/`prompt`, `test_list`/`test`, and optionally `code` / `task_id`.
    HuggingFace source: google-research-datasets/mbpp (sanitized split recommended).
    """

    DEFAULT_PATH = 'dataset/mbpp/mbpp.jsonl'

    def __init__(self, data_source: Optional[str] = None, max_samples: int = 200) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.load_data()

    def load_data(self):
        path = _require_local_file(
            self.data_source,
            'MBPP',
            'download google-research-datasets/mbpp (sanitized) into dataset/mbpp/',
        )
        for i, item in enumerate(_iter_json_or_jsonl(path)):
            if i >= self.max_samples:
                break
            prompt = item.get('prompt') or item.get('text') or item.get('description')
            if prompt is None:
                raise KeyError(f'MBPP record missing prompt/text field: keys={list(item.keys())}')

            test = item.get('test')
            if test is None and 'test_list' in item:
                test_list = item['test_list']
                test = '\n'.join(test_list) if isinstance(test_list, list) else str(test_list)
            if test is None:
                raise KeyError(f'MBPP record missing test/test_list field: keys={list(item.keys())}')

            entry_point = item.get('entry_point') or item.get('func_name') or 'task'
            self.prompts.append(prompt)
            self.references.append({
                'task': prompt,
                'test': test,
                'entry_point': entry_point,
                'task_id': item.get('task_id') or item.get('id'),
            })


class DS1000Dataset(BaseDataset):
    """
    DS-1000 data-science code benchmark loader.

    Expects local JSON/JSONL under dataset/ds1000/ with prompt / test (or code_context) fields.
    HuggingFace source: xlangai/DS-1000.
    Optional library filter via --library / library= (e.g. Pandas, Numpy).
    """

    DEFAULT_PATH = 'dataset/ds1000/ds1000.jsonl'

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        library: Optional[str] = None,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.library = library
        self.load_data()

    def load_data(self):
        path = _require_local_file(
            self.data_source,
            'DS-1000',
            'download xlangai/DS-1000 into dataset/ds1000/',
        )
        count = 0
        for item in _iter_json_or_jsonl(path):
            if count >= self.max_samples:
                break
            meta = item.get('metadata') or {}
            lib = item.get('library') or meta.get('library') or meta.get('lib')
            if self.library is not None and lib is not None:
                if str(lib).lower() != str(self.library).lower():
                    continue

            prompt = item.get('prompt') or item.get('problem') or item.get('code_context')
            if prompt is None:
                raise KeyError(f'DS-1000 record missing prompt field: keys={list(item.keys())}')

            test = item.get('test') or item.get('test_code') or item.get('reference_code') or ''
            entry_point = item.get('entry_point') or meta.get('entry_point') or 'solution'
            self.prompts.append(prompt)
            self.references.append({
                'task': prompt,
                'test': test,
                'entry_point': entry_point,
                'task_id': item.get('task_id') or item.get('id') or meta.get('problem_id'),
                'library': lib,
            })
            count += 1


class HumanEvalPackDataset(BaseDataset):
    """
    HumanEvalPack multi-language code benchmark loader.

    Expects local JSON/JSONL under dataset/humanevalpack/.
    HuggingFace source: bigcode/humanevalpack.
    Optional language filter via language= (e.g. python, java, go).
    """

    DEFAULT_PATH = 'dataset/humanevalpack/humanevalpack.jsonl'

    def __init__(
        self,
        data_source: Optional[str] = None,
        max_samples: int = 200,
        language: Optional[str] = None,
    ) -> None:
        super().__init__(max_samples)
        self.data_source = data_source or self.DEFAULT_PATH
        self.language = language
        self.load_data()

    def load_data(self):
        path = _require_local_file(
            self.data_source,
            'HumanEvalPack',
            'download bigcode/humanevalpack into dataset/humanevalpack/',
        )
        count = 0
        for item in _iter_json_or_jsonl(path):
            if count >= self.max_samples:
                break
            lang = item.get('language') or item.get('lang')
            if self.language is not None and lang is not None:
                if str(lang).lower() != str(self.language).lower():
                    continue

            prompt = item.get('prompt') or item.get('declaration')
            if prompt is None:
                raise KeyError(f'HumanEvalPack record missing prompt field: keys={list(item.keys())}')

            test = item.get('test') or item.get('tests') or ''
            entry_point = item.get('entry_point') or 'solution'
            self.prompts.append(prompt)
            self.references.append({
                'task': prompt,
                'test': test,
                'entry_point': entry_point,
                'task_id': item.get('task_id') or item.get('name') or item.get('id'),
                'language': lang,
            })
            count += 1


if __name__ == '__main__':
    d1 = C4Dataset('dataset/c4/processed_c4.json', max_samples=100)
    print(f'C4: {d1.prompt_nums} prompts')
    d2 = HumanEvalDataset('dataset/human_eval/test.jsonl', max_samples=100)
    print(f'HumanEval: {d2.prompt_nums} prompts, {d2.reference_nums} references')
