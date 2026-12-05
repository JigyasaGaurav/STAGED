"""Task `realized_summary` (040): realized-benefit statistics per observation state, tau, budget.

Per (n_observed, tau, budget): greedy design median / min / max over seeds of P(D < 0), median of
the coefficient of variation sd(D) / E D and of the 5% quantile of D / E D; the same medians for the
random designs (all reps and seeds pooled); max sample-mean relative error (formula check).
Writes realized_summary.{json,md} into `out_dir` (default: the run dir).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.summarize import load_records
from src.utils.io import write_json


def _key(r: dict[str, Any]) -> tuple[int, float, int]:
    return int(r["gp.n_observed"]), float(r["gp.tau"]), int(r["budget"])


def summarize(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key in sorted({_key(r) for r in recs}):
        g = [r for r in recs if _key(r) == key and r["design"] == "greedy"]
        rnd = [r for r in recs if _key(r) == key and r["design"] == "random"]
        p = np.array([r["p_negative"] for r in g])  # (seeds,)
        rows.append({
            "n_observed": key[0], "tau": key[1], "budget": key[2], "n_seeds": len(g),
            "p_neg_median": float(np.median(p)), "p_neg_min": float(p.min()),
            "p_neg_max": float(p.max()),
            "cv_median": float(np.median([r["cv"] for r in g])),
            "q05_rel_median": float(np.median([r["q05_rel"] for r in g])),
            "random_p_neg_median": float(np.median([r["p_negative"] for r in rnd])),
            "random_cv_median": float(np.median([r["cv"] for r in rnd])),
            "F_greedy_over_random": float(np.median([r["F"] for r in g])
                                          / np.median([r["F"] for r in rnd])),
            "mc_mean_relerr_max": float(max(r["mc_mean_relerr"] for r in g + rnd)),
        })  # fmt: skip
    return rows


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    rows = summarize(load_records(run_dir))
    out = Path(cfg.get("out_dir") or run_dir)
    write_json(out / "realized_summary.json", {"rows": rows})
    lines = ["| obs | tau | k | seeds | greedy P(D<0) med [min, max] | greedy cv med | "
             "greedy q05(D/F) med | random P(D<0) med | random cv med | F greedy/random | "
             "MC mean relerr max |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r['n_observed']} | {r['tau']} | {r['budget']} | {r['n_seeds']} | "
            f"{r['p_neg_median']:.3f} [{r['p_neg_min']:.3f}, {r['p_neg_max']:.3f}] | "
            f"{r['cv_median']:.2f} | {r['q05_rel_median']:.2f} | {r['random_p_neg_median']:.3f} | "
            f"{r['random_cv_median']:.2f} | {r['F_greedy_over_random']:.2f} | "
            f"{r['mc_mean_relerr_max']:.1e} |"
        )
    (out / "realized_summary.md").write_text("\n".join(lines) + "\n")
