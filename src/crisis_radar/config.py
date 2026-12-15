"""Load and lightly validate the YAML configs in ``config/``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    """Directory holding the YAML configs (override with ``RADAR_CONFIG_DIR``)."""
    return Path(os.environ.get("RADAR_CONFIG_DIR", PROJECT_ROOT / "config"))


def data_dir() -> Path:
    """Root data directory (override with ``RADAR_DATA_DIR``)."""
    return Path(os.environ.get("RADAR_DATA_DIR", PROJECT_ROOT / "data"))


@lru_cache
def load(name: str) -> dict[str, Any]:
    """Load ``config/<name>.yaml`` as a dict."""
    path = config_dir() / f"{name}.yaml"
    with path.open() as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must contain a mapping")
    return cfg


def validate_sources(cfg: dict[str, Any]) -> list[str]:
    """Return a list of problems in ``sources.yaml`` (empty means valid)."""
    problems: list[str] = []
    for source in ("fred", "yfinance", "worldbank", "bis"):
        for sid, spec in (cfg.get(source) or {}).items():
            lag = spec.get("lag_months")
            if not isinstance(lag, int) or lag < 0:
                problems.append(f"{source}:{sid} needs a non-negative integer lag_months")
    if len(cfg.get("countries", [])) != 18:
        problems.append("countries must list the 18 JST countries")
    return problems
