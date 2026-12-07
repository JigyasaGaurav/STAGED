"""Task `edge_sensitivity` (068): how fragile is an exact greedy pick to edge-weight errors?

Real GHCN station panel and kNN graph as in `heldout_temps` (043/047), GP parameters fixed from
config (`model: {s, sigma2, tau}`, the tau-ML optima of 045/047). Per seed: the same split as
heldout_temps (targets T, existing Ob, pool P). At the cold step:
- adjoint gradient h = d(g_best - g_second)/dlog w, all edges (src.acquisition.edge_sensitivity),
  checked against central finite differences on `n_fd_edges` random edges;
- first-order crossing radius eps* = gap / ||h||_1 (relative per-edge change that closes the gap);
- for each eps in `eps`: adversarial w' = w (1 - eps sign(h)) and `n_random` random-sign controls
  w (1 +- eps); exact rescoring: does the winner change, exact vs predicted gap, and the k-step
  greedy set under w' vs the original set evaluated under w' (variance-reduction regret).
Rows go to metrics.jsonl (one per (seed, eps, kind, draw)); the cold row per seed marks it done.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.acquisition.edge_sensitivity import (
    edge_list,
    greedy_set,
    precision,
    score_and_gradient,
    variance_reduction,
)
from src.acquisition.failure import gains
from src.experiments.heldout import build_panel
from src.graphs.build import _finish, knn_weights
from src.utils.io import append_jsonl, seed_everything, write_json


def _cov(A: np.ndarray) -> np.ndarray:
    C = np.linalg.inv(A)
    return 0.5 * (C + C.T)


def _top2(C: np.ndarray, P: np.ndarray, T: np.ndarray, s2: float) -> tuple[int, int, float]:
    g = gains(C, P, T, s2)  # (|P|,)
    o = np.argsort(-g)
    return int(P[o[0]]), int(P[o[1]]), float(g[o[0]] - g[o[1]])


def _pair_gap(C: np.ndarray, b: int, r: int, T: np.ndarray, s2: float) -> float:
    g = gains(C, np.array([b, r]), T, s2)
    return float(g[0] - g[1])


def panel_edges(cfg: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Station panel + kNN graph from config -> (m, u, v, w) upper-triangle edge list."""
    panel = build_panel(cfg["panel"])
    g = cfg["graph"]
    Wm = _finish(knn_weights(panel["pts"], int(g["k"]), g["lengthscale_factor"], g["bandwidth"]))
    return (len(panel["ids"]), *edge_list(Wm.toarray()))


def split_nodes(
    m: int, seed: int, sp: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Targets, existing stations, pool: the same split as heldout_temps for this seed."""
    rng = seed_everything(seed)
    perm = rng.permutation(m)
    nt, no = int(sp["n_targets"]), int(sp["n_existing"])
    return np.sort(perm[:nt]), np.sort(perm[nt : nt + no]), np.sort(perm[nt + no :])


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    metrics = run_dir / "metrics.jsonl"
    done = set()
    if metrics.exists():
        with metrics.open() as f:
            done = {r["seed"] for r in map(json.loads, f) if r.get("kind") == "cold"}
    t0 = time.perf_counter()
    m, u, v, w = panel_edges(cfg)
    mc = cfg["model"]
    s, s2, tau = float(mc["s"]), float(mc["sigma2"]), float(mc["tau"])
    k = int(cfg["k"])
    print(f"[{time.perf_counter() - t0:6.1f}s] panel m={m} edges={u.size}", flush=True)
    for seed in [int(x) for x in cfg["seeds"]]:
        if seed in done:
            continue
        T, Ob, P = split_nodes(m, seed, cfg["split"])
        C = _cov(precision(m, u, v, w, s, tau, Ob, s2))  # (m, m)
        b, r, gap = _top2(C, P, T, s2)
        a = s * w  # (E,) edge coefficients in A
        gb, hb = score_and_gradient(C, b, T, s2, u, v, a)
        gr, hr = score_and_gradient(C, r, T, s2, u, v, a)
        h = hb - hr  # (E,) d gap / d log w
        # finite-difference check of the adjoint gradient on a few edges (relative step 1e-6)
        erng = np.random.default_rng([seed, 68])
        fd_err = []
        for e in erng.choice(u.size, size=min(int(cfg["n_fd_edges"]), u.size), replace=False):
            st = 1e-6
            wp, wn = w.copy(), w.copy()
            wp[e] *= np.exp(st)
            wn[e] *= np.exp(-st)
            gp = _pair_gap(_cov(precision(m, u, v, wp, s, tau, Ob, s2)), b, r, T, s2)
            gn = _pair_gap(_cov(precision(m, u, v, wn, s, tau, Ob, s2)), b, r, T, s2)
            fd = (gp - gn) / (2 * st)
            fd_err.append(abs(fd - h[e]) / max(np.abs(h).max(), 1e-300))
        S0, F0 = greedy_set(C, P, T, s2, k)
        top = np.argsort(-np.abs(h))[:10]
        cold = {"seed": seed, "kind": "cold", "m": m, "n_edges": int(u.size), "best": b,
                "second": r, "g_best": gb, "gap": gap, "rel_gap": gap / gb,
                "h_l1": float(np.abs(h).sum()), "eps_star": gap / float(np.abs(h).sum()),
                "h_top10_share": float(np.abs(h[top]).sum() / np.abs(h).sum()),
                "fd_rel_err_max": float(max(fd_err)), "set": S0, "F": F0}  # fmt: skip
        rows = []
        for eps in [float(x) for x in cfg["eps"]]:
            draws = [("adversarial", 0, -np.sign(h))]
            draws += [("random", d, erng.choice([-1.0, 1.0], size=u.size))
                      for d in range(int(cfg["n_random"]))]  # fmt: skip
            for kind, d, sgn in draws:
                w2 = w * (1.0 + eps * sgn)  # (E,) relative change bounded by eps per edge
                C2 = _cov(precision(m, u, v, w2, s, tau, Ob, s2))
                b2, r2, gap2 = _top2(C2, P, T, s2)
                S2, F2 = greedy_set(C2, P, T, s2, k)
                F0p = variance_reduction(C2, S0, T, s2)  # original set under the perturbed model
                rows.append({"seed": seed, "kind": kind, "draw": d, "eps": eps,
                             "winner_changed": b2 != b, "new_best": b2,
                             "pair_gap_exact": _pair_gap(C2, b, r, T, s2),
                             "pair_gap_pred": gap + eps * float(sgn @ h),
                             "set_overlap": len(set(S2) & set(S0)), "F_pert_greedy": F2,
                             "F_pert_orig": F0p, "regret": 1.0 - F0p / F2})  # fmt: skip
        for row in rows + [cold]:  # cold row last: marks the seed complete
            append_jsonl(metrics, row)
        msg = f"seed {seed}: gap {gap:.3g} eps* {cold['eps_star']:.3g}"
        print(
            f"[{time.perf_counter() - t0:6.1f}s] {msg} fd {cold['fd_rel_err_max']:.1e}", flush=True
        )
    write_json(run_dir / "done.json", {"seconds": time.perf_counter() - t0, "m": m})
