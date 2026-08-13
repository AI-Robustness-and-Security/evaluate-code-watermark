# Copyright 2024–2025 evaluate-code-watermark.
#
# Shared generation cache for RQ1 (quality / Pass@k) and RQ2 (detectability).
# Either experiment can generate first; the other reuses the same WM/unWM samples.

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from evaluation.tools.code_completion import (
    postprocess_completion,
    stop_words_for,
    watermark_code_stopping,
)
from evaluation.tools.text_editor import TruncateTaskTextEditor
from experiments.common import ensure_output_dir, write_json

# Shared cache stores prompt-stripped + dataset-stop-truncated completions
# (code-watermark postprocess). RQ1/RQ2 both consume these texts as-is.
CACHE_COMPLETION_EDITORS = (
    "TruncateTaskTextEditor",
    "code_completion.postprocess_completion",
)


def model_slug(model_name: str) -> str:
    """Filesystem-safe short name from a HF id or path."""
    slug = model_name.rstrip("/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", slug)


def build_cache_path(
    output_dir: str | Path,
    algorithm: str,
    dataset: str,
    model: str,
    n_samples: int,
    generations_path: Optional[str] = None,
) -> Path:
    if generations_path:
        return Path(generations_path)
    root = ensure_output_dir(Path(output_dir) / "generations")
    return root / f"{algorithm}_{dataset}_{model_slug(model)}_n{n_samples}.json"


def load_generations(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Generation cache not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_generations(path: str | Path, payload: Dict[str, Any]) -> Path:
    return write_json(path, payload)


def strip_prompt(text: str, prompt: str) -> str:
    """Strip the generation prompt (same as TruncateTaskTextEditor)."""
    return TruncateTaskTextEditor().edit(text, prompt)


def finalize_completion(raw_text: str, prompt: str, dataset_name: str) -> str:
    """Strip prompt, then truncate at dataset stop words (code-watermark)."""
    return postprocess_completion(strip_prompt(raw_text, prompt), dataset_name)


def generate_samples_for_dataset(
    watermark,
    dataset,
    n_samples: int,
    dataset_name: str,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """
    Generate n_samples watermarked and unwatermarked completions per prompt.

    Uses HF StoppingCriteria when the watermark path calls ``generate``, then
    stores TruncateTask + dataset-stop-truncated completions for detect/Pass@k.
    """
    tasks: List[Dict[str, Any]] = []
    indices = range(dataset.prompt_nums)
    bar = tqdm(indices, desc="Generating", leave=True) if show_progress else indices

    for i in bar:
        prompt = dataset.get_prompt(i)
        reference = dataset.get_reference(i)
        task_id = reference.get("task_id", i)

        wm_list: List[str] = []
        unwm_list: List[str] = []
        for _ in range(n_samples):
            with watermark_code_stopping(watermark, prompt, dataset_name):
                wm_raw = watermark.generate_watermarked_text(prompt)
                unwm_raw = watermark.generate_unwatermarked_text(prompt)
            wm_list.append(finalize_completion(wm_raw, prompt, dataset_name))
            unwm_list.append(finalize_completion(unwm_raw, prompt, dataset_name))

        tasks.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "reference": reference,
                "watermarked": wm_list,
                "unwatermarked": unwm_list,
            }
        )
    return tasks


def generate_or_load(
    *,
    watermark,
    dataset,
    algorithm: str,
    dataset_name: str,
    model: str,
    n_samples: int,
    output_dir: str = "outputs",
    generations_path: Optional[str] = None,
    reuse_generations: bool = True,
    force_regenerate: bool = False,
    seed: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    config_path: Optional[str] = None,
    temperature: Optional[float] = None,
    dtype: Optional[str] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Return a generation cache dict, loading from disk when possible.

    If force_regenerate or cache missing / reuse disabled, generate and save.
    """
    path = build_cache_path(
        output_dir, algorithm, dataset_name, model, n_samples, generations_path
    )

    if reuse_generations and not force_regenerate and path.is_file():
        cache = load_generations(path)
        meta = cache.get("meta", {})
        if int(meta.get("n_samples", -1)) != int(n_samples):
            raise ValueError(
                f"Cache n_samples={meta.get('n_samples')} != requested {n_samples}: {path}"
            )
        if meta.get("algorithm") and meta["algorithm"] != algorithm:
            raise ValueError(
                f"Cache algorithm={meta.get('algorithm')} != requested {algorithm}: {path}"
            )
        if meta.get("dataset") and meta["dataset"] != dataset_name:
            raise ValueError(
                f"Cache dataset={meta.get('dataset')} != requested {dataset_name}: {path}"
            )
        print(f"Reusing generations from {path}")
        return cache

    print(f"Generating n_samples={n_samples} → {path}")
    tasks = generate_samples_for_dataset(
        watermark,
        dataset,
        n_samples=n_samples,
        dataset_name=dataset_name,
        show_progress=show_progress,
    )
    payload = {
        "meta": {
            "algorithm": algorithm,
            "dataset": dataset_name,
            "model": model,
            "n_samples": n_samples,
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "config_path": config_path,
            "temperature": temperature,
            "dtype": dtype,
            "completion_editors": list(CACHE_COMPLETION_EDITORS),
            "stop_words": stop_words_for(dataset_name),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "path": str(path),
        },
        "tasks": tasks,
    }
    save_generations(path, payload)
    print(f"Wrote generations to {path}")
    return payload
