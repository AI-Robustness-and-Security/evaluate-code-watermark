# Copyright 2024–2025 evaluate-code-watermark.
#
# HKUNLP DS-1000 download + problem loading (code-watermark pin).

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
import warnings
from pathlib import Path
from typing import Any, List, Optional

# Same commit as code-watermark/lm_eval/tasks/ds1000.py
_DS1000_COMMIT = "49c1c543ada8b58138181333cdc62e613204efcf"
_SRC_URL = (
    f"https://github.com/HKUNLP/DS-1000/blob/{_DS1000_COMMIT}/ds1000.py?raw=true"
)
_ZIP_URL = (
    f"https://github.com/HKUNLP/DS-1000/blob/{_DS1000_COMMIT}/ds1000_data.zip?raw=true"
)

DEFAULT_ROOT = Path("dataset/ds1000")

DS1000_LIBRARY_KEYS = {
    "numpy": "Numpy",
    "pandas": "Pandas",
    "scipy": "Scipy",
    "matplotlib": "Matplotlib",
    "sklearn": "Sklearn",
    "tensorflow": "Tensorflow",
    "pytorch": "Pytorch",
}


def _ensure_source(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    src = root / "ds1000.py"
    if src.is_file():
        return src
    warnings.warn(f"Downloading DS-1000 source to {src}")
    with urllib.request.urlopen(_SRC_URL, timeout=120) as response:
        src.write_bytes(response.read())
    (root / "__init__.py").touch()
    return src


def _ensure_data(root: Path) -> Path:
    data_dir = root / "ds1000_data"
    if data_dir.is_dir():
        return data_dir
    warnings.warn(f"Downloading DS-1000 data zip into {root}")
    with urllib.request.urlopen(_ZIP_URL, timeout=600) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(root)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {data_dir} after extracting DS-1000 zip; got {list(root.iterdir())}"
        )
    return data_dir


def ensure_ds1000(root: Path | str = DEFAULT_ROOT) -> Path:
    """Download source + data if missing. Returns extracted ``ds1000_data`` dir."""
    root = Path(root)
    _ensure_source(root)
    return _ensure_data(root)


def _import_official(root: Path):
    root = Path(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from ds1000 import DS1000Dataset as OfficialDS1000Dataset  # type: ignore

    return OfficialDS1000Dataset


def canonicalize_library(library: Optional[str]) -> Optional[str]:
    if library is None or str(library).strip().lower() in ("", "all"):
        return None
    key = str(library).strip().lower()
    if key not in DS1000_LIBRARY_KEYS:
        raise ValueError(
            f"Unknown DS-1000 library {library!r}; "
            f"choose from {sorted(DS1000_LIBRARY_KEYS)} or all."
        )
    return DS1000_LIBRARY_KEYS[key]


def load_ds1000_problems(
    *,
    root: Path | str = DEFAULT_ROOT,
    library: Optional[str] = None,
    download: bool = True,
) -> List[Any]:
    """Return completion-mode DS1000Problem objects (Matplotlib included)."""
    root = Path(root)
    data_dir = ensure_ds1000(root) if download else root / "ds1000_data"
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"DS-1000 data not found at {data_dir}. "
            "Pass --from_huggingface to download the HKUNLP zip."
        )
    official_cls = _import_official(root)
    bundled = official_cls(str(data_dir), mode="Completion").data
    key = canonicalize_library(library)
    if key is None:
        problems: List[Any] = []
        for lib_name in DS1000_LIBRARY_KEYS.values():
            problems.extend(list(bundled[lib_name]))
        return problems
    return list(bundled[key])
