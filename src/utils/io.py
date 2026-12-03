"""Run directories, seeding, and JSON writers shared by every task."""

from __future__ import annotations

import datetime as dt
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed `random` and numpy's legacy state, and return a fresh Generator."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    return np.random.default_rng(seed)


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_dirty() -> bool | None:
    """True if tracked files differ from HEAD, so results can be traced to clean code."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _provenance() -> dict[str, Any]:
    return {"_git_commit": git_commit(), "_git_dirty": git_dirty()}


def make_run_dir(cfg: dict[str, Any]) -> Path:
    """Create `results/<idea>/<YYYYMMDD>/<exp_name>/` and save the resolved config.

    Never reuses a directory: a numeric suffix is appended if the name already exists.
    If `output.run_dir` is set (sharded launches), that existing directory is used as is;
    the launcher already wrote its cfg.json, and each shard saves `cfg_<shard>.json`.
    """
    out = cfg["output"]
    if out.get("run_dir"):
        run_dir = Path(out["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / f"cfg_{out['shard']}.json", {**cfg, **_provenance()})
        return run_dir
    base = Path(out.get("root", "results")) / out["idea"] / dt.date.today().strftime("%Y%m%d")
    run_dir = base / out["exp_name"]
    k = 1
    while run_dir.exists():
        run_dir = base / f"{out['exp_name']}_r{k}"
        k += 1
    run_dir.mkdir(parents=True)
    write_json(run_dir / "cfg.json", {**cfg, **_provenance()})
    return run_dir


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_default))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, default=_default) + "\n")
