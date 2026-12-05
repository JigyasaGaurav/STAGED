"""Task `priority_audit` (037): over which range of group priorities is the greedy path unchanged?

Per (sweep point, seed): build the problem, split the targets into two groups at the median of
coordinate `split_axis` (T1: coordinate >= median), follow the exact greedy path at alpha0 for
max(budgets) steps with a dense covariance (Sherman-Morrison updates, failure.observe_cov), and
intersect the per-step stability intervals (priority.stability_interval). For each budget k one
row: the path interval [lo, hi], its width, the step and side that bind it, and the nominal
relative top-2 gap at the binding step.
`check_grid` > 0: rerun the greedy path at that many alpha values in [0, 1] and record whether
every alpha strictly inside [lo, hi] gives the nominal path and every alpha outside does not
(formula check; a path can coincide again far outside, which is reported, not an error).
`value_regret` true (needs check_grid): also the value loss of the alpha0 design at every grid
alpha, 1 - F_a(S_alpha0) / F_a(S_a), where F_a(S) = a F1(S) + (1 - a) F2(S) is affine in a for a
fixed set (W(a) is linear in a) and F_g(S) is the sum of the path's per-step group gains (038/094).
Negative values mean the alpha0 design beats greedy at a (greedy is not optimal).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.failure import observe_cov
from src.acquisition.priority import group_gains, stability_interval
from src.experiments.acquire import sweep_points
from src.experiments.failure import _completed
from src.gp.model import build_problem
from src.utils.io import append_jsonl, seed_everything, write_json


def greedy_path(
    C0: np.ndarray, pool: np.ndarray, T1: np.ndarray, T2: np.ndarray, s2: float,
    alpha: float, steps: int,
) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:  # fmt: skip
    """Exact greedy picks at priority alpha and, per step, (cand, g1, g2) before the pick."""
    C, cand, picks, states = C0.copy(), pool.copy(), [], []
    for _ in range(steps):
        g1, g2 = group_gains(C, cand, T1, T2, s2)
        b = int(cand[np.argmax(alpha * g1 + (1 - alpha) * g2)])
        states.append((cand, g1, g2))
        picks.append(b)
        observe_cov(C, b, s2)
        cand = cand[cand != b]
    return picks, states


def path_values(
    picks: list[int], states: list[tuple[np.ndarray, np.ndarray, np.ndarray]], k: int
) -> tuple[float, float]:
    """(F1, F2) of the first k picks: sums of the chosen candidates' group gains at pick time."""
    f1 = f2 = 0.0
    for b, (cand, g1, g2) in zip(picks[:k], states[:k], strict=True):
        j = int(np.flatnonzero(cand == b)[0])
        f1, f2 = f1 + float(g1[j]), f2 + float(g2[j])
    return f1, f2


def value_loss(f0: tuple[float, float], fa: tuple[float, float], a: float) -> float:
    """1 - F_a(S0) / F_a(S_a) for group values f0 = (F1, F2) of S0 and fa of S_a."""
    v0, va = a * f0[0] + (1 - a) * f0[1], a * fa[0] + (1 - a) * fa[1]
    return 1.0 - v0 / va


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    budgets = sorted(int(b) for b in cfg["budgets"])
    alpha0 = float(cfg.get("alpha0", 0.5))
    axis = int(cfg.get("split_axis", 1))
    n_grid = int(cfg.get("check_grid", 0))
    regret = bool(cfg.get("value_regret", False))
    if regret and n_grid < 2:
        raise ValueError("value_regret needs check_grid >= 2")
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
            x = prob.coords[T, axis]
            T1, T2 = T[x >= np.median(x)], T[x < np.median(x)]
            K = budgets[-1]
            picks, states = greedy_path(C0, pool, T1, T2, s2, alpha0, K)
            steps = []  # per step: (lo, hi, side-binding info, rel gap)
            for t, (cand, g1, g2) in enumerate(states):
                g = alpha0 * g1 + (1 - alpha0) * g2
                jb = int(np.flatnonzero(cand == picks[t])[0])
                top2 = np.sort(g)[-2:]
                lo, hi, _, _ = stability_interval(g1, g2, jb, alpha0)
                steps.append((lo, hi, float((top2[1] - top2[0]) / top2[1])))
            grid = np.linspace(0.0, 1.0, n_grid) if n_grid > 0 else np.array([])
            grid_runs = [greedy_path(C0, pool, T1, T2, s2, float(a), K) for a in grid]
            grid_paths = [p for p, _ in grid_runs]
            base = {"point": pi, **point["params"], "seed": seed, "n": prob.n,
                    "pool": int(pool.size), "n_t1": int(T1.size), "n_t2": int(T2.size),
                    "alpha0": alpha0}  # fmt: skip
            rows = []
            for k in budgets:
                los = np.array([s[0] for s in steps[:k]])
                his = np.array([s[1] for s in steps[:k]])
                lo, hi = float(los.max()), float(his.min())
                t_lo, t_hi = int(np.argmax(los)), int(np.argmin(his))
                row = {**base, "budget": k, "lo": lo, "hi": hi, "width": hi - lo,
                       "bind_step_lo": t_lo, "bind_step_hi": t_hi,
                       "gap_at_bind_lo": steps[t_lo][2], "gap_at_bind_hi": steps[t_hi][2],
                       "step_widths": [s[1] - s[0] for s in steps[:k]],
                       "rel_gap_steps": [s[2] for s in steps[:k]],
                       "picks": picks[:k]}  # fmt: skip
                if n_grid:
                    same = np.array([p[:k] == picks[:k] for p in grid_paths])
                    inside = (grid > lo) & (grid < hi)
                    row["grid_inside_ok"] = bool(same[inside].all())
                    outside = (grid < lo) | (grid > hi)
                    row["grid_outside_same"] = int(same[outside].sum())
                    row["grid_width_same"] = float(same.mean())  # fraction of grid with same path
                if regret:
                    f0 = path_values(picks, states, k)
                    row["F0"] = list(f0)
                    row["value_loss_grid"] = [
                        value_loss(f0, path_values(p, st, k), float(a))
                        for a, (p, st) in zip(grid, grid_runs, strict=True)
                    ]  # fmt: skip
                rows.append(row)
            for row in rows:  # one block per (point, seed): a crash reruns the whole point
                append_jsonl(metrics, row)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:7.1f}s] point {pi} seed {seed} done", flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"),
               {"seconds": time.perf_counter() - t_start})  # fmt: skip
