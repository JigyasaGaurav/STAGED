"""Task `realized_benefit` (040, queue 97): how often does an expected-good design make the realized
target prediction error worse?

Per (sweep point, seed): build the problem, dense C0 = A^{-1} (current posterior), the exact
greedy path for max(budgets) steps (failure.greedy_picks), and for each budget k the
realized-benefit law of the greedy design and of `n_random` random k-designs from the same pool
(realized.py). Per design: exact E D (= F(S)) and Var D, and from `n_draws` samples P(D < 0),
quantiles of D / F, and the sample mean (formula check).
One JSON row per (point, seed, budget, design) in metrics[_<shard>].jsonl.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.failure import greedy_picks
from src.acquisition.realized import benefit_law, benefit_moments, sample_benefit
from src.experiments.acquire import sweep_points
from src.experiments.failure import _completed
from src.gp.model import build_problem
from src.utils.io import append_jsonl, seed_everything, write_json


def _design_stats(
    C0: np.ndarray, S: np.ndarray, T: np.ndarray, s2: float, n_draws: int, rng: np.random.Generator
) -> dict[str, Any]:
    G, J = benefit_law(C0, S, T, s2)
    mean, var = benefit_moments(G, J)
    D = sample_benefit(G, J, n_draws, rng)  # (n_draws,)
    q = np.quantile(D / mean, [0.01, 0.05, 0.5])
    return {"F": mean, "std": float(np.sqrt(var)), "cv": float(np.sqrt(var) / mean),
            "p_negative": float((D < 0).mean()), "q01_rel": float(q[0]), "q05_rel": float(q[1]),
            "median_rel": float(q[2]),
            "mc_mean_relerr": float(abs(D.mean() - mean) / mean)}  # fmt: skip


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    budgets = sorted(int(b) for b in cfg["budgets"])
    n_random = int(cfg.get("n_random", 5))
    n_draws = int(cfg.get("n_draws", 100_000))
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in seeds:
            if (pi, seed) in done:
                continue
            rng = seed_everything(seed)
            prob = build_problem(point["problem"], rng)
            C0 = np.linalg.inv(prob.A.toarray())  # (n, n) dense: n is a few thousand here
            C0 = 0.5 * (C0 + C0.T)  # symmetrize the computed inverse (rounding only)
            T, s2, pool = prob.targets, prob.sigma2, prob.candidates.copy()
            picks = greedy_picks(C0, pool, T, s2, budgets[-1])
            rows = []
            for k in budgets:
                base = {"point": pi, **point["params"], "seed": seed, "budget": k, "n": prob.n,
                        "n_targets": int(T.size)}  # fmt: skip
                S = np.array(picks[:k])
                rows.append({**base, "design": "greedy",
                             **_design_stats(C0, S, T, s2, n_draws, rng)})  # fmt: skip
                for r in range(n_random):
                    Sr = rng.choice(pool, size=k, replace=False)
                    rows.append({**base, "design": "random", "rep": r,
                                 **_design_stats(C0, Sr, T, s2, n_draws, rng)})  # fmt: skip
            for row in rows:  # one block per (point, seed): a crash reruns the whole point
                append_jsonl(metrics, row)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:7.1f}s] point {pi} seed {seed} done", flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"),
               {"seconds": time.perf_counter() - t_start})  # fmt: skip
