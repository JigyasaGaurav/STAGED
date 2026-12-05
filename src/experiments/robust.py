"""Task `robust_audit` (041): can one design serve a whole priority range [lo, hi]?

Same problems and north/south split as 037/039. Per (sweep point, seed) and budget k:
- V_a: value of the plain greedy design at each of `grid` priorities a in [0, 1] (039's grid).
- designs: `mid` (greedy at alpha0, 039's design), `maximin` (robust_greedy, cap None),
  `saturate` (fixed-budget SATURATE), `tuned` (greedy at the mixture priority, among the
  `bound_weights` mixtures, whose design has the best worse-endpoint ratio).
- per design: value loss 1 - F_a(S) / V_a at every grid a; max over [lo, hi] and over [0, 1],
  loss at alpha0, worse-endpoint ratio.
- `ratio_bound`: U = min over mixture weights of the online bound (see src/acquisition/robust.py),
  so no k-set has worse-endpoint ratio above U (loss floor 1 - U relative to greedy).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.robust import mixture_weights, online_bound, robust_greedy, saturate
from src.experiments.acquire import sweep_points
from src.experiments.failure import _completed
from src.experiments.priority import greedy_path, path_values
from src.gp.model import build_problem
from src.utils.io import append_jsonl, seed_everything, write_json


def _value(f: tuple[float, float], a: float) -> float:
    """F_a = a F1 + (1 - a) F2 for group values f = (F1, F2)."""
    return a * f[0] + (1 - a) * f[1]


def _losses(f: np.ndarray, grid: np.ndarray, Vg: np.ndarray) -> np.ndarray:
    """1 - F_a(S) / V_a on the grid for group values f = (F1, F2). -> (len(grid),)"""
    return 1.0 - (grid * f[0] + (1 - grid) * f[1]) / Vg


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    budgets = sorted(int(b) for b in cfg["budgets"])
    alpha0 = float(cfg.get("alpha0", 0.5))
    axis = int(cfg.get("split_axis", 1))
    ends = np.array([float(a) for a in cfg.get("robust_range", [0.25, 0.75])])  # (2,)
    grid = np.linspace(0.0, 1.0, int(cfg.get("check_grid", 101)))
    weights = np.linspace(0.0, 1.0, int(cfg.get("bound_weights", 21)))
    sat_iters = int(cfg.get("saturate_iters", 20))
    inside = (grid >= ends[0] - 1e-12) & (grid <= ends[1] + 1e-12)
    i0 = int(np.argmin(np.abs(grid - alpha0)))
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in seeds:
            if (pi, seed) in done:
                continue
            t0 = time.perf_counter()
            rng = seed_everything(seed)
            prob = build_problem(point["problem"], rng)
            C0 = np.linalg.inv(prob.A.toarray())  # (n, n) dense: n is a few thousand here
            C0 = 0.5 * (C0 + C0.T)  # symmetrize the computed inverse (rounding only)
            T, s2, pool = prob.targets, prob.sigma2, prob.candidates.copy()
            x = prob.coords[T, axis]
            T1, T2 = T[x >= np.median(x)], T[x < np.median(x)]
            K = budgets[-1]

            args = (C0, pool, T1, T2, s2)
            grid_runs = [greedy_path(*args, float(a), K) for a in grid]
            mid = greedy_path(*args, alpha0, K)
            end_runs = [greedy_path(*args, float(a), K) for a in ends]
            base = {"point": pi, **point["params"], "seed": seed, "n": prob.n,
                    "pool": int(pool.size), "n_t1": int(T1.size), "n_t2": int(T2.size),
                    "alpha0": alpha0, "robust_range": ends.tolist()}  # fmt: skip
            rows = []
            for k in budgets:
                Vg = np.array([_value(path_values(p, st, k), a)
                               for a, (p, st) in zip(grid, grid_runs, strict=True)])  # fmt: skip
                V = np.array([_value(path_values(p, st, k), a)
                              for a, (p, st) in zip(ends, end_runs, strict=True)])  # fmt: skip
                designs: dict[str, tuple[list[int], np.ndarray]] = {}
                designs["mid"] = (mid[0][:k], np.array(path_values(*mid, k)))
                p_mm, f_mm, _ = robust_greedy(C0, pool, T1, T2, s2, ends, V, k)
                designs["maximin"] = (p_mm, f_mm)
                p_sat, f_sat, c_sat = saturate(C0, pool, T1, T2, s2, ends, V, k, sat_iters)
                designs["saturate"] = (p_sat, f_sat)
                bounds, tuned = [], None
                for w in weights:
                    u = mixture_weights(ends, V, float(w))
                    a_w = u[0] / (u[0] + u[1])  # greedy argmax is scale-free
                    pw, stw = greedy_path(C0, pool, T1, T2, s2, a_w, k)
                    fw = np.array(path_values(pw, stw, k))
                    bounds.append(online_bound(C0, pool, T1, T2, s2, u, pw, k))
                    rmin = float(np.min((ends * fw[0] + (1 - ends) * fw[1]) / V))
                    if tuned is None or rmin > tuned[0]:
                        tuned = (rmin, float(a_w), pw, fw)
                designs["tuned"] = (tuned[2], tuned[3])
                row = {**base, "budget": k, "V_ends": V.tolist(),
                       "ratio_bound": float(min(bounds)),
                       "loss_floor": 1.0 - float(min(bounds)),
                       "bound_by_weight": bounds, "saturate_cap": c_sat,
                       "tuned_alpha": tuned[1]}  # fmt: skip
                for name, (picks, f) in designs.items():
                    loss = _losses(f, grid, Vg)
                    r_end = (ends * f[0] + (1 - ends) * f[1]) / V
                    row[f"{name}_F"] = f.tolist()
                    row[f"{name}_picks"] = [int(b) for b in picks]
                    row[f"{name}_loss_range"] = float(loss[inside].max())
                    row[f"{name}_loss_all"] = float(loss.max())
                    row[f"{name}_loss_alpha0"] = float(loss[i0])
                    row[f"{name}_end_ratio"] = float(r_end.min())
                    row[f"{name}_loss_grid"] = loss.tolist()
                rows.append(row)
            for row in rows:  # one block per (point, seed): a crash reruns the whole point
                append_jsonl(metrics, row)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:7.1f}s] point {pi} seed {seed} done "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)  # fmt: skip
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"),
               {"seconds": time.perf_counter() - t_start})  # fmt: skip
