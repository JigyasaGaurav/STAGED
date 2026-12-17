"""Task `selinv_screen` (069): all-target cold-step scoring by selected inversion + bounds.

Per seed (problem from `build_problem`: station kNN graph, all targets, random pool):
- direct baseline: SuperLU factor of the METIS-permuted A (natural column order), then one solve
  per candidate in batches; q_i = ||A^{-1} e_i||^2, d_i = sigma2 + (A^{-1})_ii, exact argmax.
- selinv: fixed-order LDL' of A - hI, A, A + hI (h = h_frac * lam_floor), Takahashi diagonals,
  bounds g_i in [lo_i, hi_i] = [(1 - h^2/lam0^2) Q_i, Q_i] / (sigma2 + C_ii) (inflated by fp_margin
  for rounding: Q is a difference of two diagonals), contenders = {i : hi_i >= max_j lo_j}, exact
  scores for contenders by solves with the A factor; argmax over contenders.
Writes one metrics row per seed (times split by phase, factor nnz, selinv flops, contenders,
winner agreement). Hypothesis and verdict: agent doc 069.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.gp.model import build_problem
from src.solvers.ordering import metis_nested_dissection
from src.solvers.selinv import (
    ldl_natural,
    selected_inverse_diag,
    selinv_flops,
    shifted_q_bounds,
    warmup_selinv,
)
from src.utils.io import append_jsonl, seed_everything, write_json


def exact_qd(
    lu: Any, cand: np.ndarray, batch: int, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """q_i = ||W^{1/2} A^{-1} e_i||^2 and d_i = (A^{-1})_ii for cand (m,), solving in batches.

    mask: (n,) bool target indicator (W = diag(mask)); None means all targets (W = I).
    """
    n = lu.shape[0]
    q, d = np.empty(cand.size), np.empty(cand.size)
    for s in range(0, cand.size, batch):
        c = cand[s : s + batch]
        E = np.zeros((n, c.size))
        E[c, np.arange(c.size)] = 1.0
        X = lu.solve(E)  # (n, b)
        q[s : s + c.size] = np.sum((X if mask is None else X[mask]) ** 2, axis=0)
        d[s : s + c.size] = X[c, np.arange(c.size)]
    return q, d


def _exact_scores(lu: Any, cand: np.ndarray, sigma2: float, batch: int) -> np.ndarray:
    """g_i = ||A^{-1} e_i||^2 / (sigma2 + (A^{-1})_ii) for cand (in the permuted order)."""
    q, d = exact_qd(lu, cand, batch)
    return q / (sigma2 + d)


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    from scipy.sparse.linalg import splu

    metrics = run_dir / "metrics.jsonl"
    done = set()
    if metrics.exists():
        with metrics.open() as f:
            done = {r["seed"] for r in map(json.loads, f)}
    sc = cfg["selinv"]
    batch = int(sc.get("batch", 256))
    backend = str(sc.get("backend", "dense"))
    t_warm = warmup_selinv(backend)  # JIT compile/cache load, kept out of the timed sweeps
    for seed in [int(x) for x in cfg["seeds"]]:
        if seed in done:
            continue
        rng = seed_everything(seed)
        prob = build_problem(cfg["problem"], rng)
        if prob.targets.size != prob.n:
            raise ValueError("selinv_screen needs all targets (q_i = (A^-2)_ii)")
        t = time.perf_counter()
        perm = metis_nested_dissection(prob.A, **cfg.get("nd_metis", {}))  # new -> old
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        Ap = sp.csc_matrix(prob.A[perm][:, perm])
        cand = inv[prob.candidates]  # candidate ids in the permuted order
        t_order = time.perf_counter() - t

        t = time.perf_counter()
        lu = splu(Ap, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                  options={"Equil": False, "SymmetricMode": True})  # fmt: skip
        g = _exact_scores(lu, cand, prob.sigma2, batch)
        best = int(cand[np.argmax(g)])
        t_direct = time.perf_counter() - t

        lam0 = float(prob.lam_floor)
        h = float(sc["h_frac"]) * lam0
        eye = sp.identity(prob.n, format="csc")
        t = time.perf_counter()
        L0, D0 = ldl_natural(Ap)
        Lm, Dm = ldl_natural(Ap - h * eye)
        Lp, Dp = ldl_natural(Ap + h * eye)
        t_fact = time.perf_counter() - t
        t = time.perf_counter()
        c0 = selected_inverse_diag(L0, D0, backend=backend)
        cm = selected_inverse_diag(Lm, Dm, backend=backend)
        cp = selected_inverse_diag(Lp, Dp, backend=backend)
        t_selinv = time.perf_counter() - t
        t = time.perf_counter()
        qlo, qhi = shifted_q_bounds(cm[cand], cp[cand], h, lam0)
        # Q is a difference of two diagonals; widen by fp_margin so rounding cannot drop the winner
        m = float(sc.get("fp_margin", 1e-8))
        lo = qlo * (1 - m) / (prob.sigma2 + c0[cand])
        hi = qhi * (1 + m) / (prob.sigma2 + c0[cand])
        cont = cand[hi >= lo.max()]
        gc = _exact_scores(lu, cont, prob.sigma2, batch)
        best_s = int(cont[np.argmax(gc)])
        t_screen = time.perf_counter() - t
        # correctness diagnostics (not timed): bounds contain the exact scores
        viol = int(np.sum((g < lo * (1 - 1e-12)) | (g > hi * (1 + 1e-12))))
        diag_err = float(np.max(np.abs(c0[cand] - _diag_from_lu(lu, cand, batch))))
        t_sel = t_fact + t_selinv + t_screen
        row = {"seed": seed, "n": prob.n, "pool": int(cand.size), "h_frac": float(sc["h_frac"]),
               "nnz_L": int(L0.nnz), "selinv_flops": selinv_flops(L0),
               "t_order": t_order, "t_direct": t_direct, "t_fact3": t_fact,
               "t_selinv3": t_selinv, "t_screen": t_screen, "t_selinv_total": t_sel,
               "ratio_selinv_direct": t_sel / t_direct, "contenders": int(cont.size),
               "same_winner": best == best_s, "bound_violations": viol,
               "diag_max_abs_err": diag_err, "backend": backend,
               "t_jit_warmup": t_warm, "peak_rss_gb": _peak_rss_gb(),
               "rel_gap_top2": _rel_gap(g)}  # fmt: skip
        append_jsonl(metrics, row)
        print(json.dumps(row), flush=True)
    write_json(run_dir / "done.json", {"ok": True})


def _diag_from_lu(lu: Any, cand: np.ndarray, batch: int) -> np.ndarray:
    n = lu.shape[0]
    out = np.empty(cand.size)
    for s in range(0, cand.size, batch):
        c = cand[s : s + batch]
        E = np.zeros((n, c.size))
        E[c, np.arange(c.size)] = 1.0
        out[s : s + c.size] = lu.solve(E)[c, np.arange(c.size)]
    return out


def _rel_gap(g: np.ndarray) -> float:
    top = np.sort(g)[-2:]
    return float((top[1] - top[0]) / top[1])


def _peak_rss_gb() -> float:
    """Peak resident memory of this process so far (Linux ru_maxrss is in KiB)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
