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
    PROMPT_MODE_COMPLETION,
    decoded_prompt_prefix,
    format_generation_prompt,
    postprocess_completion,
    stop_words_for,
    watermark_code_stopping,
)
from evaluation.tools.text_editor import TruncateTaskTextEditor
from experiments.common import ensure_output_dir, write_json

# 1 -> 2: samples are drawn in one batched generate with per-sample watermark
# keys and top_p, so version-1 caches (identical PF/Unbiased samples, no top_p)
# are rejected rather than silently mixed with new ones.
CACHE_VERSION = 2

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


def prompt_mode_filename_suffix(prompt_mode: str) -> str:
    """Empty for completion (legacy cache names); ``_instruct`` otherwise."""
    mode = (prompt_mode or PROMPT_MODE_COMPLETION).strip().lower()
    if mode == PROMPT_MODE_COMPLETION:
        return ""
    return f"_{mode}"


# Eval defaults (see experiments.common --temperature / --top_p). Non-default
# values get a path suffix so T=1.0 EXPEdit runs cannot silently reuse T=0.2 caches.
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.95


def sampling_filename_suffix(
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> str:
    """Empty at defaults; else ``_T1`` / ``_T0.5_p0.9`` etc."""
    parts: List[str] = []
    if temperature is not None and abs(float(temperature) - DEFAULT_TEMPERATURE) > 1e-9:
        parts.append(f"T{float(temperature):g}")
    if top_p is not None and abs(float(top_p) - DEFAULT_TOP_P) > 1e-9:
        parts.append(f"p{float(top_p):g}")
    return ("_" + "_".join(parts)) if parts else ""


def dataset_filename_slug(
    dataset: str,
    language: Optional[str] = None,
    library: Optional[str] = None,
) -> str:
    """Cache / detect / quality stem: ``humanevalpack-cpp``, ``ds1000-numpy``, …"""
    key = dataset.lower().replace("-", "").replace("_", "")
    if key == "humanevalpack" and language:
        return f"humanevalpack-{str(language).strip().lower()}"
    if key in ("ds1000", "ds-1000") and library:
        lib = str(library).strip().lower()
        if lib and lib != "all":
            return f"ds1000-{lib}"
        return "ds1000"
    return dataset


def build_cache_path(
    output_dir: str | Path,
    algorithm: str,
    dataset: str,
    model: str,
    n_samples: int,
    generations_path: Optional[str] = None,
    prompt_mode: str = PROMPT_MODE_COMPLETION,
    language: Optional[str] = None,
    library: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> Path:
    if generations_path:
        return Path(generations_path)
    root = ensure_output_dir(Path(output_dir) / "generations")
    suffix = prompt_mode_filename_suffix(prompt_mode)
    sample_suffix = sampling_filename_suffix(temperature, top_p)
    slug = dataset_filename_slug(dataset, language=language, library=library)
    return root / (
        f"{algorithm}_{slug}_{model_slug(model)}_n{n_samples}"
        f"{sample_suffix}{suffix}.json"
    )


def load_generations(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Generation cache not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_generations(path: str | Path, payload: Dict[str, Any]) -> Path:
    return write_json(path, payload)


def strip_prompt(text: str, prompt: str, tokenizer=None) -> str:
    """Strip the generation prompt (same as TruncateTaskTextEditor).

    When ``tokenizer`` is given, also try the ``skip_special_tokens`` decoding
    of ``prompt`` — instruct chat templates encode special tokens that
    ``generate()`` then drops.
    """
    if text.startswith(prompt):
        return text[len(prompt) :]
    if tokenizer is not None:
        decoded = decoded_prompt_prefix(tokenizer, prompt)
        if decoded and text.startswith(decoded):
            return text[len(decoded) :]
        if decoded:
            return TruncateTaskTextEditor().edit(text, decoded)
    return TruncateTaskTextEditor().edit(text, prompt)


def finalize_completion(
    raw_text: str,
    prompt: str,
    dataset_name: str,
    tokenizer=None,
    language: Optional[str] = None,
) -> str:
    """Strip prompt, then truncate at dataset stop words (code-watermark)."""
    return postprocess_completion(
        strip_prompt(raw_text, prompt, tokenizer=tokenizer),
        dataset_name,
        language=language,
    )


def _batch_sizes(n_samples: int, batch_size: Optional[int]) -> List[int]:
    """Split n_samples into per-``generate`` chunks (``n_copies`` in bigcode)."""
    size = int(batch_size or n_samples)
    if size <= 0:
        raise ValueError(f"gen_batch_size must be positive, got {batch_size}")
    size = min(size, n_samples)
    full, remainder = divmod(n_samples, size)
    return [size] * full + ([remainder] if remainder else [])


def generate_samples_for_dataset(
    watermark,
    dataset,
    n_samples: int,
    dataset_name: str,
    show_progress: bool = True,
    prompt_mode: str = PROMPT_MODE_COMPLETION,
    batch_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Generate n_samples watermarked and unwatermarked completions per prompt.

    Samples are drawn in batches via ``num_return_sequences`` rather than one
    call at a time. Besides being far cheaper, this is where deterministic
    keyed decoders (PF, EXPEdit, Unbiased) get one key per sequence: their
    processors draw fresh offsets in ``preprocess(batch)``, without which every
    sample from a prompt would be byte-identical.

    Uses HF StoppingCriteria when the watermark path calls ``generate``, then
    stores TruncateTask + dataset-stop-truncated completions for detect/Pass@k.
    Cache ``prompt`` is always the raw dataset prompt (for Pass@k).
    """
    tokenizer = getattr(getattr(watermark, "config", None), "generation_tokenizer", None)
    tasks: List[Dict[str, Any]] = []
    indices = range(dataset.prompt_nums)
    bar = tqdm(indices, desc="Generating", leave=True) if show_progress else indices
    chunks = _batch_sizes(n_samples, batch_size)

    for i in bar:
        prompt = dataset.get_prompt(i)
        gen_prompt = format_generation_prompt(tokenizer, prompt, prompt_mode)
        reference = dataset.get_reference(i)
        task_id = reference.get("task_id", i)
        language = reference.get("language")

        def _finalize(raw: str) -> str:
            return finalize_completion(
                raw, gen_prompt, dataset_name, tokenizer=tokenizer, language=language
            )

        wm_list: List[str] = []
        unwm_list: List[str] = []
        key_offsets: List[int] = []
        for chunk in chunks:
            with watermark_code_stopping(
                watermark, gen_prompt, dataset_name, language=language
            ):
                wm_raw = watermark.generate_watermarked_batch(gen_prompt, chunk)
                unwm_raw = watermark.generate_unwatermarked_batch(gen_prompt, chunk)
            offsets = watermark.last_key_offsets()
            if offsets is not None:
                key_offsets.extend(offsets)
            wm_list.extend(_finalize(text) for text in wm_raw)
            unwm_list.extend(_finalize(text) for text in unwm_raw)

        task: Dict[str, Any] = {
            "task_id": task_id,
            "prompt": prompt,
            "reference": reference,
            "watermarked": wm_list,
            "unwatermarked": unwm_list,
        }
        # Only recorded for detectors that score against a fixed key. EXPEdit
        # recovers its offset by searching every alignment, so it reports none.
        if key_offsets:
            task["watermarked_key_offsets"] = key_offsets
        tasks.append(task)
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
    top_p: Optional[float] = None,
    dtype: Optional[str] = None,
    prompt_mode: str = PROMPT_MODE_COMPLETION,
    language: Optional[str] = None,
    library: Optional[str] = None,
    show_progress: bool = True,
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Return a generation cache dict, loading from disk when possible.

    If force_regenerate or cache missing / reuse disabled, generate and save.
    """
    path = build_cache_path(
        output_dir,
        algorithm,
        dataset_name,
        model,
        n_samples,
        generations_path,
        prompt_mode=prompt_mode,
        language=language,
        library=library,
        temperature=temperature,
        top_p=top_p,
    )

    if reuse_generations and not force_regenerate and path.is_file():
        cache = load_generations(path)
        meta = cache.get("meta", {})
        cached_version = int(meta.get("cache_version", 1))
        if cached_version != CACHE_VERSION:
            raise ValueError(
                f"Cache version {cached_version} != {CACHE_VERSION}: {path}. "
                "Version 1 caches predate batched re-keyed sampling (identical "
                "samples for PF/Unbiased, no top_p) and are not comparable. "
                "Regenerate with --force_regenerate."
            )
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
        cached_mode = meta.get("prompt_mode", PROMPT_MODE_COMPLETION)
        if cached_mode != prompt_mode:
            raise ValueError(
                f"Cache prompt_mode={cached_mode!r} != requested {prompt_mode!r}: {path}"
            )
        # Missing meta.temperature ⇒ legacy default 0.2 (same as CLI default).
        cached_t = float(meta["temperature"]) if meta.get("temperature") is not None else DEFAULT_TEMPERATURE
        cached_p = float(meta["top_p"]) if meta.get("top_p") is not None else DEFAULT_TOP_P
        req_t = float(temperature) if temperature is not None else DEFAULT_TEMPERATURE
        req_p = float(top_p) if top_p is not None else DEFAULT_TOP_P
        if abs(cached_t - req_t) > 1e-9 or abs(cached_p - req_p) > 1e-9:
            raise ValueError(
                f"Cache sampling T={cached_t:g}/top_p={cached_p:g} != "
                f"requested T={req_t:g}/top_p={req_p:g}: {path}. "
                "Use a matching --temperature/--top_p, a separate "
                "--generations_path, or --force_regenerate."
            )
        print(f"Reusing generations from {path}")
        return cache

    print(f"Generating n_samples={n_samples} prompt_mode={prompt_mode} → {path}")
    tasks = generate_samples_for_dataset(
        watermark,
        dataset,
        n_samples=n_samples,
        dataset_name=dataset_name,
        show_progress=show_progress,
        prompt_mode=prompt_mode,
        batch_size=batch_size,
    )
    payload = {
        "meta": {
            "cache_version": CACHE_VERSION,
            "algorithm": algorithm,
            "dataset": dataset_name,
            "model": model,
            "n_samples": n_samples,
            "gen_batch_size": int(batch_size or n_samples),
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "config_path": config_path,
            "temperature": temperature,
            "top_p": top_p,
            "dtype": dtype,
            "prompt_mode": prompt_mode,
            "language": language,
            "library": library,
            "completion_editors": list(CACHE_COMPLETION_EDITORS),
            "stop_words": stop_words_for(dataset_name, language=language),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "path": str(path),
        },
        "tasks": tasks,
    }
    save_generations(path, payload)
    print(f"Wrote generations to {path}")
    return payload
