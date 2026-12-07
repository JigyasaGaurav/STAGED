"""Task `tie_stopping` (072, queue 159): stop certifying once the gap is a weight-uncertainty tie.

Same real station panels, kNN graphs, fitted GP and splits as `edge_sensitivity` (068). Each
method in `methods` is a certified adaptive PCG selector (`select_adaptive`) that follows its own
greedy path for `k` steps; methods differ only in the stop rule:
- strict: certified exact argmax (eps ~ 0);
- tie_eps_w: also stop when max_j h_j - l_b <= eps_w ||d(g_b - g_r)/dlog w||_1 (adjoint, 2 solves);
- eps_rel: the old score-regret rule, max_j h_j - l_b <= eps_rel l_b (no model meaning).
Per step: matvecs (incl. adjoint solves), status, exact own-state regret of the pick, and for tie
evaluations the plug-in vs exact (dense) gradient norm. Per path: F(S) with the exact covariance.
Rows go to metrics.jsonl; a `path` row per (seed, method) marks it done (resumable).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.acquisition.edge_sensitivity import precision, score_and_gradient, variance_reduction
from src.acquisition.failure import gains, observe_cov
from src.acquisition.selectors import select_adaptive
from src.experiments.edge_sensitivity import panel_edges, split_nodes
from src.gp.model import GraphGPProblem
from src.utils.io import append_jsonl, write_json


def _exact_pair_l1(C: np.ndarray, pair: list[int], T: np.ndarray, s2: float,
                   u: np.ndarray, v: np.ndarray, a: np.ndarray) -> float:  # fmt: skip
    _, hb = score_and_gradient(C, pair[0], T, s2, u, v, a)
    _, hr = score_and_gradient(C, pair[1], T, s2, u, v, a)
    return float(np.abs(hb - hr).sum())


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done: set[tuple[int, str]] = set()
    if metrics.exists():
        with metrics.open() as f:
            done = {(r["seed"], r["method"]) for r in map(json.loads, f) if r["kind"] == "path"}
    t0 = time.perf_counter()
    m, u, v, w = panel_edges(cfg)
    mc = cfg["model"]
    s, s2, tau = float(mc["s"]), float(mc["sigma2"]), float(mc["tau"])
    a = s * w  # (E,) edge coefficients in A
    k = int(cfg["k"])
    print(f"[{time.perf_counter() - t0:6.1f}s] panel m={m} edges={u.size}", flush=True)
    for seed in [int(x) for x in cfg["seeds"]]:
        T, Ob, P = split_nodes(m, seed, cfg["split"])
        A0 = precision(m, u, v, w, s, tau, Ob, s2)  # (m, m)
        C0 = np.linalg.inv(A0)
        C0 = 0.5 * (C0 + C0.T)
        for mcfg in cfg["methods"]:
            name = mcfg["name"]
            if (seed, name) in done:
                continue
            # lambda_min(A) >= s tau: L is PSD and observations only add PSD terms.
            prob = GraphGPProblem(sp.csr_matrix(A0), P.copy(), T, s2, s * tau, Ob.copy())
            C = C0.copy()
            S: list[int] = []
            total = 0
            for step in range(k):
                sel = select_adaptive(prob, mcfg)
                g = gains(C, prob.candidates, T, s2)  # (|P|,) exact own-state scores
                gbest = float(g.max())
                gch = float(g[np.flatnonzero(prob.candidates == sel.chosen)[0]])
                ex = sel.extra
                row = {"seed": seed, "kind": "step", "method": name, "step": step,
                       "chosen": sel.chosen, "status": sel.status, "matvecs": sel.work["matvecs"],
                       "tie_matvecs": ex["tie_matvecs"], "tie_evals": ex["tie_evals"],
                       "tie_tol": ex["tie_tol"], "final_gap": ex["final_gap"],
                       "exact_best": int(prob.candidates[np.argmax(g)]),
                       "g_best": gbest, "step_regret": (gbest - gch) / gbest}  # fmt: skip
                if ex["tie_pair"] is not None:
                    exact = _exact_pair_l1(C, ex["tie_pair"], T, s2, u, v, a)
                    row["tie_tol_exact"] = float(mcfg["tie_eps_w"]) * exact
                append_jsonl(metrics, row)
                total += sel.work["matvecs"]
                S.append(sel.chosen)
                observe_cov(C, sel.chosen, s2)
                prob = prob.observe(sel.chosen)
            F = variance_reduction(C0, S, T, s2)
            append_jsonl(metrics, {"seed": seed, "kind": "path", "method": name, "set": S,
                                   "F": F, "matvecs": total})  # fmt: skip
            print(f"[{time.perf_counter() - t0:6.1f}s] seed {seed} {name}: matvecs {total} "
                  f"F {F:.6g}", flush=True)  # fmt: skip
    write_json(run_dir / "done.json", {"seconds": time.perf_counter() - t0, "m": m})
