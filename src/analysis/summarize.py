"""Task `summarize`: aggregate metrics.jsonl over seeds into summary.md / summary.json.

Writes into the run dir itself (never a subdirectory).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.plots import interval_trace, work_by_step, work_vs_error
from src.utils.io import write_json

NUMERIC = [
    "matvecs",
    "work_equiv",
    "check_matvecs",
    "wall_seconds",
    "regret",
    "rel_regret",
    "true_rel_gap",
    "fp_lam",  # fp-safe certificate: Gershgorin floor of the stored matrix
    # patch_adaptive diagnostics (024); absent for other methods, skipped then.
    "patch_seconds",
    "warm_retired_frac",
    "warm_rnorm_median",
    "ball_size_mean",
    "iters_mean",
]
MAXED = ["fp_max_eta_over_r"]  # worst case over runs: rounding term / computed residual


def load_records(run_dir: Path, pattern: str = "metrics*.jsonl") -> list[dict[str, Any]]:
    """Read metrics.jsonl or every per-shard metrics_<shard>.jsonl in the run dir."""
    records: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob(pattern)):
        with path.open() as f:
            records.extend(json.loads(line) for line in f)
    return records


def aggregate(records: list[dict[str, Any]], sweep_keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = (*(r.get(k) for k in sweep_keys), r["step"], r["method"])
        groups[key].append(r)
    rows = []
    for key, rs in groups.items():
        row: dict[str, Any] = dict(zip([*sweep_keys, "step", "method"], key, strict=True))
        row["n_runs"] = len(rs)
        for k in NUMERIC:
            v = np.array([r[k] for r in rs if r.get(k) is not None], dtype=float)
            if v.size:
                row[f"{k}_mean"], row[f"{k}_std"] = float(v.mean()), float(v.std(ddof=0))
        for k in MAXED:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                row[f"{k}_max"] = float(max(v))
        row["best_rate"] = float(np.mean([r["is_best"] for r in rs]))
        row["status"] = dict(Counter(r["status"] for r in rs))
        rows.append(row)
    return rows


def to_markdown(rows: list[dict[str, Any]], sweep_keys: list[str]) -> str:
    head = [
        *sweep_keys,
        "step",
        "method",
        "n",
        "matvecs",
        "work_equiv",
        "rel_regret",
        "best",
        "wall_s",
        "status",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r[k]) for k in sweep_keys] + [
            str(r["step"]),
            r["method"],
            str(r["n_runs"]),
            f"{r['matvecs_mean']:.0f} ± {r['matvecs_std']:.0f}",
            f"{r.get('work_equiv_mean', float('nan')):.0f}",
            f"{r['rel_regret_mean']:.2e} ± {r['rel_regret_std']:.1e}",
            f"{r['best_rate']:.2f}",
            f"{r['wall_seconds_mean']:.3f}",
            ", ".join(f"{k}:{v}" for k, v in r["status"].items()),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"]) if run_dir is None else run_dir
    run_cfg = json.loads((run_dir / "cfg.json").read_text())
    sweep_keys = list((run_cfg.get("sweep") or {}).keys())
    records = load_records(run_dir)
    rows = aggregate(records, sweep_keys)
    if cfg.get("plots", True):
        work_vs_error(records, run_cfg, run_dir)
        interval_trace(records, run_cfg, run_dir)
        work_by_step(records, run_cfg, run_dir)
    write_json(run_dir / "summary.json", rows)
    (run_dir / "summary.md").write_text(to_markdown(rows, sweep_keys))
    print((run_dir / "summary.md").read_text())
