"""Task `failure_summary` (034): single-sensor failure audit per observation state, tau, budget.

Greedy designs (one per seed): worst-failure retained fraction 1 - max_b d_b / F (median, min,
fraction >= `threshold`), mean retained vs 1 - 1/k, max sum_b d_b / F (<= 1 under submodularity),
fraction where the worst sensor is the first greedy pick, explicit-removal check errors.
Random designs: worst retained (median), F_greedy / F_random (median over seeds of the per-seed
median). Writes failure_summary.{json,md,pdf} into `out_dir` (default: the run dir).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def _key(r: dict[str, Any]) -> tuple[int, float, int]:
    return int(r["gp.n_observed"]), float(r["gp.tau"]), int(r["budget"])


def summarize(recs: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    rows = []
    states = sorted({(int(r["gp.n_observed"]), float(r["gp.tau"])) for r in recs})
    for obs, tau in states:
        for k in sorted({int(r["budget"]) for r in recs}):
            sel = [r for r in recs if _key(r) == (obs, tau, k)]
            gr = [r for r in sel if r["design"] == "greedy"]
            rd = [r for r in sel if r["design"] == "random"]
            w = np.array([r["retained_worst"] for r in gr])  # (seeds,)
            rw = np.array([r["retained_worst"] for r in rd])  # (seeds * n_random,)
            ratio = [r["F"] / np.median([x["F"] for x in rd if x["seed"] == r["seed"]]) for r in gr]
            checks = [r["check_d_relerr"] for r in gr if "check_d_relerr" in r]
            rows.append({
                "n_observed": obs, "tau": tau, "budget": k, "n_seeds": len(gr),
                "greedy_worst_median": float(np.median(w)), "greedy_worst_min": float(w.min()),
                "frac_worst_ge_threshold": float(np.mean(w >= threshold)),
                "greedy_mean_retained_median": float(np.median([r["retained_mean"] for r in gr])),
                "one_minus_1_over_k": 1 - 1 / k,
                "max_sum_d_over_F": float(max(r["d_sum"] / r["F"] for r in gr + rd)),
                "frac_worst_is_first_pick": float(np.mean([r["worst_sensor_rank"] == 0
                                                           for r in gr])),
                "random_worst_median": float(np.median(rw)),
                "F_greedy_over_random_median": float(np.median(ratio)),
                "check_d_relerr_max": float(max(checks)) if checks else None,
            })  # fmt: skip
    return rows


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    thr = float(cfg.get("threshold", 0.8))
    rows = summarize(load_records(run_dir), thr)
    out = Path(cfg.get("out_dir") or run_dir)
    write_json(out / "failure_summary.json", {"threshold": thr, "rows": rows})
    lines = [f"| obs | tau | k | greedy worst med [min] | frac >= {thr} | greedy mean | 1-1/k | "
             "max sum d/F | worst = 1st pick | random worst med | F greedy/random |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r['n_observed']} | {r['tau']} | {r['budget']} | {r['greedy_worst_median']:.3f} "
            f"[{r['greedy_worst_min']:.3f}] | {r['frac_worst_ge_threshold']:.1f} | "
            f"{r['greedy_mean_retained_median']:.3f} | {r['one_minus_1_over_k']:.3f} | "
            f"{r['max_sum_d_over_F']:.4f} | {r['frac_worst_is_first_pick']:.1f} | "
            f"{r['random_worst_median']:.3f} | {r['F_greedy_over_random_median']:.2f} |"
        )
    (out / "failure_summary.md").write_text("\n".join(lines) + "\n")
    states = sorted({(r["n_observed"], r["tau"]) for r in rows})
    fig, axes = plt.subplots(1, len(states), figsize=(2.8 * len(states), 2.6), sharey=True)
    for ax, (obs, tau) in zip(np.atleast_1d(axes), states, strict=True):
        sub = [r for r in rows if (r["n_observed"], r["tau"]) == (obs, tau)]
        ks = [r["budget"] for r in sub]
        ax.plot(ks, [r["greedy_worst_median"] for r in sub], "o-", label="greedy, worst failure")
        ax.plot(ks, [r["random_worst_median"] for r in sub], "s--", label="random, worst failure")
        ax.plot(ks, [r["one_minus_1_over_k"] for r in sub], ":", color="0.5", label="1 - 1/k")
        ax.set_title(f"obs {obs}, tau {tau}", fontsize=8)
        ax.set_xlabel("budget k")
    np.atleast_1d(axes)[0].set_ylabel("retained fraction of F")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "failure_summary.pdf")
    print(f"failure_summary: {len(rows)} rows -> {out}")
