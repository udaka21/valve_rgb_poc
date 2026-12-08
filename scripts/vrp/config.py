"""Configuration loading and path resolution (paths are relative to the config file)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


class PipelineError(RuntimeError):
    """A clear, user-facing failure (bad input, missing file, failed check)."""


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise PipelineError(f"Config file not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_root"] = str(path.parent)
    return cfg


def resolve(cfg: dict, p: str | Path | None) -> Path | None:
    if p is None:
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else (Path(cfg["_root"]) / p).resolve()


def path(cfg: dict, key: str) -> Path:
    return resolve(cfg, cfg["paths"][key])


def write_json(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


def read_json(p: Path):
    if not Path(p).is_file():
        raise PipelineError(f"Missing file: {p}")
    with open(p) as f:
        return json.load(f)


def _json_default(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def main_guard(fn):
    """Run a script's main(); print PipelineError cleanly and exit with code 2."""
    try:
        sys.exit(fn() or 0)
    except PipelineError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)
