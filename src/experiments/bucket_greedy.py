"""Task `bucket_greedy`: bucket screening carried across greedy steps (062).

Per (sweep point, seed): fixed pool of P candidates, k bucket solves once at step 0. Every step:
refactor the current A (METIS + SuperLU, timed, shared by both methods), referee = exact scores
of every remaining candidate (the unscreened cost, timed), screened selector = bounds from the
carried Z plus exact solves in decreasing-bound order. The referee's argmax is observed (both
methods follow the same path); Z is then updated by Sherman-Morrison with the picked column
(`update_buckets`), which the screened selector already solved. At the last step a fresh bucket
solve measures the drift of the carried Z.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.bounds import exact_scores
from src.acquisition.screening import (
    bucket_rhs,
    bucket_upper_bounds,
    is_m_matrix,
    screened_argmax,
    split_buckets,
    split_priority,
    update_buckets,
)
from src.experiments.acquire import sweep_points
from src.gp.model import build_problem
from src.solvers.direct import DirectFactor, factorize
from src.utils.io import append_jsonl, seed_everything, write_json


def _block_solve(fac: DirectFactor, n: int, B: np.ndarray, block: int) -> np.ndarray:
    out = np.empty_like(B)  # (n, k), solved in blocks like the candidate columns
    for s in range(0, B.shape[1], block):
        out[:, s : s + block] = fac.solve(B[:, s : s + block])
    return out


class _Exact:
    """exact(idx) for screened_argmax; keeps the column of the best candidate seen."""

    def __init__(self, fac: DirectFactor, prob, batch: int) -> None:
        self.fac, self.prob, self.batch = fac, prob, batch
        self.best_g, self.best_col = -np.inf, None

    def __call__(self, j: np.ndarray) -> np.ndarray:
        c = self.prob.candidates[j]
        S = self.fac.solve_columns(self.prob.n, c, self.batch)  # (n, |j|)
        g = exact_scores(S, c, self.prob.targets, self.prob.sigma2)
        b = int(np.argmax(g))
        if g[b] > self.best_g:
            self.best_g, self.best_col = float(g[b]), S[:, b].copy()
        return g


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    sc, d = cfg["screen"], cfg["direct"]
    k, block, tol = int(sc["buckets"]), int(sc["eval_batch"]), float(sc["check_rel_tol"])
    n_steps = int(cfg["greedy_steps"])
    rf = sc.get("refine") or {}  # adaptive bucket refinement (064); off unless trigger_frac > 0
    trigger = float(rf.get("trigger_frac", 0.0))
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in (int(s) for s in cfg["seeds"]):
            rng = seed_everything(seed)
            prob = build_problem(point["problem"], rng)
            if not is_m_matrix(prob.A):
                raise ValueError("A is not an M-matrix: bucket bounds would be invalid")
            H = bucket_rhs(prob.n, prob.targets, k, np.random.default_rng([seed, k]))
            Z, t_bucket0 = None, 0.0
            split_rng = np.random.default_rng([seed, k, 1])
            for step in range(n_steps):
                t0 = time.perf_counter()
                fac = factorize(prob.A, d["ordering"], prob.coords, nd_metis=d.get("nd_metis"))
                t_fac = time.perf_counter() - t0
                if Z is None:
                    t0 = time.perf_counter()
                    Z = _block_solve(fac, prob.n, H, block)
                    t_bucket0 = time.perf_counter() - t0
                t0 = time.perf_counter()
                g = _Exact(fac, prob, block)(np.arange(prob.candidates.size))  # referee
                t_plain = time.perf_counter() - t0
                t0 = time.perf_counter()
                ub = bucket_upper_bounds(Z, prob.candidates, prob.A.diagonal(), prob.sigma2)
                ex = _Exact(fac, prob, block)
                bi, bg, n_eval = screened_argmax(ub, ex, block)
                t_screen = time.perf_counter() - t0
                ref = int(np.argmax(g))
                j = int(prob.candidates[ref])
                n_ref, t_ref, k_step = 0, 0.0, int(H.shape[1])
                if (
                    trigger > 0.0
                    and step < n_steps - 1
                    and n_eval > trigger * prob.candidates.size
                    and H.shape[1] < int(rf["k_max"])
                ):  # split the buckets inflating the survivors' bounds, with the current factor
                    t0 = time.perf_counter()
                    surv = np.flatnonzero(ub >= bg)
                    room = int(rf["k_max"]) - H.shape[1]
                    n_split = min(int(rf["n_split"]), room)
                    cols = (
                        np.arange(min(H.shape[1], room))
                        if rf["mode"] == "all"
                        else split_priority(Z[prob.candidates], surv, n_split)
                    )

                    def solve(B: np.ndarray, f=fac, n=prob.n) -> np.ndarray:
                        return _block_solve(f, n, B, block)

                    H, Z, n_ref = split_buckets(H, Z, cols, solve, split_rng)
                    t_ref = time.perf_counter() - t0
                rec = {
                    "point": pi, **point["params"], "seed": seed, "step": step,
                    "k": k_step,
                    "refine_solves": n_ref, "refine_seconds": t_ref,
                    "pool": int(prob.candidates.size), "n": prob.n,
                    "factor_seconds": t_fac, "bucket0_seconds": t_bucket0 if step == 0 else 0.0,
                    "unscreened_seconds": t_plain, "screened_seconds": t_screen,
                    "n_eval": n_eval, "violations": int(np.sum(ub < g * (1.0 - tol))),
                    "pruned_oracle": float(np.mean(ub < g[ref])),
                    "same_pick": bool(bi == ref), "pick_gap": float(g[ref] - bg),
                    "infl_median": float(np.median(ub / g)), "g_max": float(g[ref]),
                }  # fmt: skip
                if step == n_steps - 1:  # drift of the carried Z vs a fresh solve
                    Zf = _block_solve(fac, prob.n, H, block)
                    rec["carry_drift_max_rel"] = float(np.max(np.abs(Z - Zf)) / np.max(np.abs(Zf)))
                append_jsonl(metrics, rec)
                print(
                    f"[{time.perf_counter() - t_start:7.1f}s] {point['params']} seed {seed} "
                    f"step {step}: eval {n_eval}/{rec['pool']} viol {rec['violations']} "
                    f"same {rec['same_pick']}",
                    flush=True,
                )
                if bi == ref:  # the screened selector already solved the picked column
                    s_j = ex.best_col
                else:
                    s_j = fac.solve_columns(prob.n, np.array([j]), 1)[:, 0]
                Z = update_buckets(Z, H, s_j, j, prob.sigma2)
                prob = prob.observe(j)
    done_name = f"done_{shard}.json" if shard else "done.json"
    write_json(run_dir / done_name, {"seconds": time.perf_counter() - t_start})
