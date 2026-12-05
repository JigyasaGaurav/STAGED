"""Task `priority_summary` (037): path-stability widths per observation state, tau, budget.

Per (n_observed, tau, budget) over seeds: median / min / max width of the exact alpha interval
on which the greedy path is unchanged, fraction with width >= `threshold`, median single-step
width (each step alone), median relative top-2 gap at the binding steps, and the brute-force
grid checks (all inside-grid paths nominal; grid share with the nominal path).
Writes priority_summary.{json,md} into `out_dir` (default: the run dir).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.summarize import load_records
from src.utils.io import write_json


def _key(r: dict[str, Any]) -> tuple[int, float, int]:
    return int(r["gp.n_observed"]), float(r["gp.tau"]), int(r["budget"])


def summarize(recs: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({_key(r) for r in recs})
    for obs, tau, k in keys:
        sel = [r for r in recs if _key(r) == (obs, tau, k)]
        w = np.array([r["width"] for r in sel])  # (seeds,)
        steps = np.concatenate([r["step_widths"] for r in sel])  # (seeds * k,)
        gaps = [min(r["gap_at_bind_lo"], r["gap_at_bind_hi"]) for r in sel]
        rows.append({
            "n_observed": obs, "tau": tau, "budget": k, "n_seeds": len(sel),
            "width_median": float(np.median(w)), "width_min": float(w.min()),
            "width_max": float(w.max()), "frac_width_ge_threshold": float(np.mean(w >= threshold)),
            "step_width_median": float(np.median(steps)),
            "bind_gap_median": float(np.median(gaps)),
            "grid_inside_ok": all(r.get("grid_inside_ok", True) for r in sel),
            "grid_share_median": float(np.median([r.get("grid_width_same", np.nan) for r in sel])),
        })  # fmt: skip
    return rows


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    thr = float(cfg.get("threshold", 0.2))
    rows = summarize(load_records(run_dir), thr)
    out = Path(cfg.get("out_dir") or run_dir)
    write_json(out / "priority_summary.json", {"threshold": thr, "rows": rows})
    lines = [f"| obs | tau | k | seeds | path width med [min, max] | frac >= {thr} | "
             "single-step width med | rel gap at binding step med | grid inside ok | "
             "grid share med |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r['n_observed']} | {r['tau']} | {r['budget']} | {r['n_seeds']} | "
            f"{r['width_median']:.4f} [{r['width_min']:.4f}, {r['width_max']:.4f}] | "
            f"{r['frac_width_ge_threshold']:.1f} | {r['step_width_median']:.3f} | "
            f"{r['bind_gap_median']:.1e} | {r['grid_inside_ok']} | {r['grid_share_median']:.3f} |"
        )
    (out / "priority_summary.md").write_text("\n".join(lines) + "\n")
