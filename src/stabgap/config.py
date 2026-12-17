"""YAML configuration loading and provenance (config + git hash) stamping."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    """Directory holding the YAML configs (override with ``STABGAP_CONFIG_DIR``)."""
    return Path(os.environ.get("STABGAP_CONFIG_DIR", REPO_ROOT / "configs"))


@lru_cache(maxsize=8)
def _load_yaml(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` recursively updated with ``override`` (inputs are not modified)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def task_names() -> list[str]:
    """Names of all configured tasks."""
    return list(_load_yaml(str(config_dir() / "tasks.yaml"))["tasks"])


def load_task_config(task: str) -> dict[str, Any]:
    """Config of one task: ``defaults`` deep-merged with the per-task section."""
    raw = _load_yaml(str(config_dir() / "tasks.yaml"))
    if task not in raw["tasks"]:
        raise KeyError(f"unknown task {task!r}; choose from {list(raw['tasks'])}")
    return deep_merge(raw["defaults"], raw["tasks"][task])


def load_calibration_config(quick: bool = False) -> dict[str, Any]:
    """Calibration config; ``quick=True`` applies the ``quick`` override section."""
    raw = copy.deepcopy(_load_yaml(str(config_dir() / "calibration.yaml")))
    override = raw.pop("quick")
    return deep_merge(raw, override) if quick else raw


def config_hash(cfg: Any, length: int = 10) -> str:
    """Short stable hash of a JSON-serialisable config."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def git_hash() -> str:
    """Current commit hash, with ``-dirty`` when the working tree has changes."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "-s") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(cfg: Any) -> dict[str, str]:
    """Metadata recorded with every output file."""
    return {
        "git_hash": git_hash(),
        "config_hash": config_hash(cfg),
        "config": json.dumps(cfg, sort_keys=True, default=str),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def seed_everything(seed: int) -> None:
    """Seed the Python, NumPy (legacy global) and torch RNGs."""
    import torch

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - SB3 uses the legacy global RNG
    torch.manual_seed(seed)
