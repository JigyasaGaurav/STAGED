"""Task `failure_audit` (034): how much does a greedy design lose when one sensor fails?

Per (sweep point, seed): build the problem, follow the exact greedy path for max(budgets) steps
with a dense covariance C updated by Sherman-Morrison (exact scores, no solver error), and for
each budget k record F(S_k), the per-sensor losses d_b (closed form, failure.py), worst and mean
retained fractions, and the same for `n_random` random k-designs from the same pool (context).
`check_explicit`: recompute F(S - b) by dense inverses for the first budget (formula check).
One JSON row per (point, seed, budget, design) in metrics[_<shard>].jsonl.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.failure import failure_losses, gains, objective_dense, observe_cov
from src.experiments.acquire import sweep_points
from src.gp.model import build_problem
from src.utils.io import append_jsonl, seed_everything, write_json


def _design_row(C0: np.ndarray, S: np.ndarray, targets: np.ndarray, s2: float) -> dict[str, Any]:
    C = C0.copy()
    for j in S:
        observe_cov(C, int(j), s2)
    F = float(np.sum(np.diag(C0)[targets] - np.diag(C)[targets]))
    d = failure_losses(C, S, targets, s2)  # (k,)
    return {
        "F": F, "d_max": float(d.max()), "d_mean": float(d.mean()), "d_sum": float(d.sum()),
        "retained_worst": float(1 - d.max() / F), "retained_mean": float(1 - d.mean() / F),
        "worst_sensor_rank": int(np.argmax(d)),  # position in the greedy order (0 = first pick)
        "_d": d, "_C": C,
    }  # fmt: skip


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {x: v for x, v in row.items() if not x.startswith("_")}


def _completed(metrics: Path) -> set[tuple[int, int]]:
    """(point, seed) pairs already written (rows of a pair are appended as one block)."""
    if not metrics.exists():
        return set()
    with metrics.open() as f:
        return {(r["point"], r["seed"]) for r in map(json.loads, f)}


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    budgets = sorted(int(b) for b in cfg["budgets"])
    n_random = int(cfg.get("n_random", 20))
    check = bool(cfg.get("check_explicit", True))
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in seeds:
            if (pi, seed) in done:
                continue
            rng = seed_everything(seed)
            prob = build_problem(point["problem"], rng)
            A0 = prob.A.toarray()  # (n, n) dense: n is a few thousand here
            C0 = np.linalg.inv(A0)
            C0 = 0.5 * (C0 + C0.T)  # symmetrize the computed inverse (rounding only)
            T, s2, pool = prob.targets, prob.sigma2, prob.candidates.copy()
            C, cand, picks = C0.copy(), pool.copy(), []
            for _ in range(budgets[-1]):  # exact greedy path
                b = int(cand[np.argmax(gains(C, cand, T, s2))])
                picks.append(b)
                observe_cov(C, b, s2)
                cand = cand[cand != b]
            rows = []
            for k in budgets:
                S = np.array(picks[:k])
                g = _design_row(C0, S, T, s2)
                base = {"point": pi, **point["params"], "seed": seed, "budget": k, "n": prob.n,
                        "pool": int(pool.size)}  # fmt: skip
                row = {**base, "design": "greedy"}
                if check and k == budgets[0]:
                    Fd = objective_dense(A0, S, T, s2)
                    lost = [Fd - objective_dense(A0, np.delete(S, i), T, s2) for i in range(k)]
                    row["check_F_relerr"] = abs(Fd - g["F"]) / Fd
                    row["check_d_relerr"] = float(np.max(np.abs(np.array(lost) - g["_d"])) / Fd)
                rows.append({**row, **_public(g)})
                for r in range(n_random):
                    Sr = rng.choice(pool, size=k, replace=False)
                    rows.append({**base, "design": "random", "rep": r,
                                 **_public(_design_row(C0, Sr, T, s2))})  # fmt: skip
            for row in rows:  # one block per (point, seed): a crash reruns the whole point
                append_jsonl(metrics, row)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:7.1f}s] point {pi} seed {seed} done", flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"),
               {"seconds": time.perf_counter() - t_start})  # fmt: skip
