"""Load config.yaml and read/write results/metrics.json.

Every number reported by the project is written to metrics.json through
`update_metrics`, so the README and CV text can be generated from one file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels above src/risk_engine/
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read config.yaml into a plain dictionary."""
    with open(path) as f:
        return yaml.safe_load(f)


def results_dir(cfg: dict[str, Any]) -> Path:
    """Results folder (created if missing)."""
    d = ROOT / cfg["paths"]["results_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def update_metrics(cfg: dict[str, Any], section: str, values: dict[str, Any]) -> Path:
    """Merge `values` into metrics.json under the key `section`."""
    path = results_dir(cfg) / "metrics.json"
    metrics: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    metrics[section] = values
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return path
