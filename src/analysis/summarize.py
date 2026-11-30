"""Task `summarize`: aggregate metrics.jsonl over seeds into summary.md / summary.json.

Writes into the run dir itself (never a subdirectory).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import write_json

NUMERIC = ["matvecs", "check_matvecs", "wall_seconds", "regret", "rel_regret", "true_rel_gap"]


def load_records(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / "metrics.jsonl").open() as f:
        return [json.loads(line) for line in f]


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
        row["best_rate"] = float(np.mean([r["is_best"] for r in rs]))
        row["status"] = dict(Counter(r["status"] for r in rs))
        rows.append(row)
    return rows


def to_markdown(rows: list[dict[str, Any]], sweep_keys: list[str]) -> str:
    head = [*sweep_keys, "step", "method", "n", "matvecs", "rel_regret", "best", "wall_s", "status"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(r[k]) for k in sweep_keys] + [
            str(r["step"]),
            r["method"],
            str(r["n_runs"]),
            f"{r['matvecs_mean']:.0f} ± {r['matvecs_std']:.0f}",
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
    rows = aggregate(load_records(run_dir), sweep_keys)
    write_json(run_dir / "summary.json", rows)
    (run_dir / "summary.md").write_text(to_markdown(rows, sweep_keys))
    print((run_dir / "summary.md").read_text())
