"""Repository paths and `config.yaml`, independent of the current working directory.

Every relative path in `config.yaml` is relative to the repository root, so scripts
and notebooks work from any directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def _find_root() -> Path:
    # UKWIND_ROOT points the package at a data checkout elsewhere (e.g. on a GPU machine).
    if "UKWIND_ROOT" in os.environ:
        return Path(os.environ["UKWIND_ROOT"]).resolve()
    # Editable install: src/ukwind/paths.py -> repo root is two levels above the package.
    for path in Path(__file__).resolve().parents:
        if (path / "pyproject.toml").is_file() and (path / "config.yaml").is_file():
            return path
    raise FileNotFoundError("Could not find the repo root; set UKWIND_ROOT")


ROOT = _find_root()
CONFIG_PATH = ROOT / "config.yaml"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"


def resolve(path: str | Path) -> Path:
    """Return `path` as absolute, treating a relative path as relative to the repo root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


@lru_cache(maxsize=None)
def _read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def config(section: str, path: str | Path | None = None) -> dict[str, Any]:
    """Return one section of `config.yaml` (or of the file at `path`)."""
    path = resolve(path) if path is not None else CONFIG_PATH
    data = _read_config(path)
    if section not in data:
        raise ValueError(f"Configuration has no {section!r} section: {path}")
    return data[section]
