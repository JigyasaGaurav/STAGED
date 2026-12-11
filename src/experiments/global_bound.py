"""Task `global_bound` (031): run k greedy steps and certify the final set against the optimum.

Per (point, seed) and budget k, along the exact greedy path (the certified selector picks the
exact maximizer at every step, which is checked):
  exact     F_k = sum of exact gains;  U = min_t [F_t + TopSum_k g(S_t)]  -> ratio F_k / U
  certified L_k = sum of chosen lo;    V_t = sum of chosen hi;
            U_cert = min_t [V_t + TopSum_k h(S_t)]                      -> ratio L_k / U_cert
The gains at t = k (after the last pick) are needed too, so k + 1 selections are run.
One JSON row per (point, seed, budget) in metrics[_<shard>].jsonl.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.global_bound import online_upper, topk_sum
from src.acquisition.registry import make_selector
from src.acquisition.selectors import select_direct
from src.experiments.acquire import _completed, sweep_points
from src.gp.model import build_problem
from src.utils.io import append_jsonl, seed_everything, write_json


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")  # launch_pool.sh runs one seed per shard
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = _completed(metrics)
    seeds = [int(s) for s in cfg["seeds"]]
    budgets = sorted(int(b) for b in cfg["budgets"])
    k_max = budgets[-1]
    mcfg = {**cfg["certified"], "keep_intervals": True}
    t_start = time.perf_counter()
    for pi, point in enumerate(sweep_points(cfg)):
        for seed in seeds:
            if (pi, seed) in done:
                continue
            rng = seed_everything(seed)
            prob = build_problem(point["problem"], rng)
            select = make_selector(mcfg)
            g_chosen, lo_chosen, hi_chosen, mismatches = [], [], [], 0
            gains_exact, gains_hi = [], []  # per step t: (m_t,) arrays over the remaining pool
            wall_cert, mv_cert, mv_tight = 0.0, 0, 0
            for _ in range(k_max + 1):
                _, g = select_direct(prob, cfg["direct"])  # (m_t,) exact gains
                sel = select(prob, mcfg)
                wall_cert += sel.wall_seconds
                mv_cert += int(sel.work["matvecs"])
                mv_tight += int(sel.extra.get("tighten_matvecs", 0))  # 033 tighten phase
                gains_exact.append(g)
                gains_hi.append(np.asarray(sel.extra["hi"]))
                b = int(np.argmax(g))
                if int(prob.candidates[b]) != sel.chosen:
                    mismatches += 1  # certified pick != exact pick (should never happen)
                g_chosen.append(float(g[b]))
                lo_chosen.append(float(sel.extra["lo"][b]))
                hi_chosen.append(float(sel.extra["hi"][b]))
                prob = prob.observe(int(prob.candidates[b]))
            for k in budgets:
                F = np.concatenate(([0.0], np.cumsum(g_chosen[:k])))  # (k+1,) F(S_t)
                V = np.concatenate(([0.0], np.cumsum(hi_chosen[:k])))
                top_g = np.array([topk_sum(gains_exact[t], k) for t in range(k + 1)])
                top_h = np.array([topk_sum(gains_hi[t], k) for t in range(k + 1)])
                U, t_u = online_upper(F, top_g)
                Uc, t_uc = online_upper(V, top_h)
                L = float(np.sum(lo_chosen[:k]))
                row = {
                    "point": pi, **point["params"], "seed": seed, "budget": k, "n": prob.n,
                    "pool": int(gains_exact[0].size), "F_greedy": float(F[-1]),
                    "U_exact": U, "t_exact": t_u, "ratio_exact": float(F[-1] / U),
                    "L_cert": L, "U_cert": Uc, "t_cert": t_uc, "ratio_cert": L / Uc,
                    "ratio_U0_exact": float(F[-1] / top_g[0]),  # prefix t = 0 only
                    "ratio_Uk_exact": float(F[-1] / (F[-1] + top_g[-1])),  # prefix t = k only
                    "pick_mismatches": mismatches, "wall_cert_seconds": wall_cert,
                    "matvecs_cert": mv_cert, "matvecs_tighten": mv_tight,  # all k_max + 1 steps
                }  # fmt: skip
                append_jsonl(metrics, row)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:7.1f}s] point {pi} seed {seed} done", flush=True)
    done_name = f"done_{shard}.json" if shard else "done.json"
    write_json(run_dir / done_name, {"seconds": time.perf_counter() - t_start})
