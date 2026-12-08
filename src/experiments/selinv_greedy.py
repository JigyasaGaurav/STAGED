"""Task `selinv_greedy` (071, queue 164): carried selected-inversion intervals over greedy steps.

All-target scores g_i = q_i / (sigma2 + d_i), q_i = (C^2)_ii, d_i = C_ii, C = A_t^{-1}; observing j
adds e_j e_j' / sigma2 to A. Per seed, `steps` greedy picks from the pool by three methods:
- direct_fresh (referee): every step refactor A_t (SuperLU, natural order after METIS) and solve
  every remaining pool column.
- direct_carried: exact cold step as above, then per step refactor A_t and two solves
  v = C e_j, u = C v; d and q change by `carry_delta` (exact Sherman-Morrison terms).
- selinv_carried: cold step of 069 (3 fixed-order LDL', Takahashi diagonals, shifted bounds
  [lo, hi] on q, d exact); per step the same two solves shift lo, hi, d exactly; contenders
  {i : g_hi_i >= max g_lo} get exact solves on A_t and their interval collapses to the value.
Every method's factor/solve time is counted. Diagnostics (untimed): bound containment of the
referee's exact q at each step, carried-q drift vs the referee.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.experiments.selinv_screen import _peak_rss_gb, exact_qd
from src.gp.model import build_problem
from src.solvers.ordering import metis_nested_dissection
from src.solvers.selinv import (
    carry_delta,
    ldl_natural,
    selected_inverse_diag,
    shifted_q_bounds,
    warmup_selinv,
)
from src.utils.io import append_jsonl, seed_everything, write_json


def _factor(A: sp.csc_matrix) -> Any:
    return splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                options={"Equil": False, "SymmetricMode": True})  # fmt: skip


def _two_solves(lu: Any, j: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """v = C e_j, u = C v (all targets: W = I) on the current factor, (n,), (n,)."""
    e = np.zeros(n)
    e[j] = 1.0
    v = lu.solve(e)
    return v, lu.solve(v)


def _observe(A: sp.csc_matrix, j: int, sigma2: float) -> sp.csc_matrix:
    """A + e_j e_j' / sigma2."""
    n = A.shape[0]
    return sp.csc_matrix(A + sp.csc_matrix(([1.0 / sigma2], ([j], [j])), shape=(n, n)))


def nd_ordered(prob: Any, cfg: dict[str, Any]) -> tuple[sp.csc_matrix, np.ndarray, float]:
    """METIS ND permutation of prob.A (n, n) and the pool in permuted ids (m,), plus its time."""
    t = time.perf_counter()
    perm = metis_nested_dissection(prob.A, **cfg.get("nd_metis", {}))  # new -> old
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    A0 = sp.csc_matrix(prob.A[perm][:, perm])
    return A0, inv[prob.candidates], time.perf_counter() - t


def carried_selinv_greedy(
    A0: sp.csc_matrix,
    cand: np.ndarray,
    s2: float,
    steps: int,
    lam0: float,
    sc: dict[str, Any],
    ref_q: list[np.ndarray] | None = None,
    carry_last: bool = False,
) -> dict[str, Any]:
    """071/073 selinv_carried greedy on the ordered A0 (n, n) and pool cand (m,), permuted ids.

    Cold: 069 shifted bounds [lo, hi] on q and exact d from three LDL'; per step contenders get
    exact solves, then two solves shift every interval exactly. ref_q (per-step exact q) only
    feeds the containment diagnostic. carry_last also applies the update for the last pick, so
    lo, hi, d describe A_S (the audit of 074 needs them). Returns picks, exact gains of the
    picks, timings, contenders, violations, final lo/hi/d, the alive mask, and per step the sum of
    the `steps` largest upper gains (031's online bound on the k-set optimum, no extra solves).
    """
    n = A0.shape[0]
    batch, margin = int(sc.get("batch", 256)), float(sc.get("fp_margin", 1e-8))
    backend = str(sc.get("backend", "dense"))
    h = float(sc["h_frac"]) * lam0
    eye = sp.identity(n, format="csc")
    t = time.perf_counter()
    c0 = selected_inverse_diag(*ldl_natural(A0), backend=backend)
    cm = selected_inverse_diag(*ldl_natural(A0 - h * eye), backend=backend)
    cp = selected_inverse_diag(*ldl_natural(A0 + h * eye), backend=backend)
    qlo, qhi = shifted_q_bounds(cm[cand], cp[cand], h, lam0)
    pad = margin * qhi  # Q is a difference of two diagonals: rounding pad, carried unchanged
    lo, hi, d = qlo - pad, qhi + pad, c0[cand].copy()
    t_cold = time.perf_counter() - t
    t_sc, A, alive, picks, gains, cont_n, viol = [], A0, np.ones(cand.size, bool), [], [], [], 0
    topk: list[float] = []
    for k in range(steps):
        t = time.perf_counter()
        lu = _factor(A)  # A_k (contender solves and the update solves)
        glo = np.where(alive, lo / (s2 + d), -np.inf)
        ghi = np.where(alive, hi / (s2 + d), -np.inf)
        cont = np.flatnonzero(ghi >= glo.max())
        # 031 online bound: OPT_k <= F(S_t) + sum of the k largest upper gains (M-matrix A)
        topk.append(float(np.sum(np.partition(ghi[alive], -min(steps, int(alive.sum())))[-steps:])))
        if ref_q is not None:  # untimed-cheap diagnostic: intervals contain the exact q
            rq = ref_q[k]
            viol += int(np.sum(alive & ((rq < lo * (1 - 1e-9)) | (rq > hi * (1 + 1e-9)))))
        qc, dc = exact_qd(lu, cand[cont], batch)
        lo[cont], hi[cont] = qc, qc  # exact now; carried exactly from here on
        gc = qc / (s2 + dc)
        ib = int(np.argmax(gc))
        b, j = int(cont[ib]), int(cand[cont[ib]])
        if k < steps - 1 or carry_last:
            v, u = _two_solves(lu, j, n)
            dd, dq = carry_delta(v[cand], u[cand], float(dc[ib]), float(v @ v), s2)
            d, lo, hi = d + dd, lo + dq, hi + dq
        alive[b] = False
        A = _observe(A, j, s2)
        t_sc.append(time.perf_counter() - t + (t_cold if k == 0 else 0.0))
        cont_n.append(int(cont.size))
        picks.append(b)
        gains.append(float(gc[ib]))
    return {"picks": picks, "gains": gains, "step_seconds": t_sc, "t_cold": t_cold,
            "contenders": cont_n, "bound_violations": viol, "lo": lo, "hi": hi, "d": d,
            "topk_upper": topk,
            "alive": alive, "A_final": A}  # fmt: skip


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg.get("output", {}).get("shard")
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    done = set()
    if metrics.exists():
        with metrics.open() as f:
            done = {(r["seed"], r["method"]) for r in map(json.loads, f)}
    sc = cfg["selinv"]
    batch, steps = int(sc.get("batch", 256)), int(cfg["greedy"]["steps"])
    backend = str(sc.get("backend", "dense"))
    t_warm = warmup_selinv(backend)  # JIT compile/cache load, kept out of the timed sweeps
    for seed in [int(x) for x in cfg["seeds"]]:
        rng = seed_everything(seed)
        prob = build_problem(cfg["problem"], rng)
        if prob.targets.size != prob.n:
            raise ValueError("selinv_greedy needs all targets (q_i = (A^-2)_ii)")
        n, s2 = prob.n, prob.sigma2
        A0, cand, t_order = nd_ordered(prob, cfg)

        # --- referee: fresh direct scoring every step (also gives exact q per step) ---
        A, alive, ref_q, ref_picks, t_fresh = A0, np.ones(cand.size, bool), [], [], []
        for _ in range(steps):
            t = time.perf_counter()
            lu = _factor(A)
            q, d = exact_qd(lu, cand, batch)  # all pool columns (picked ones masked below)
            g = np.where(alive, q / (s2 + d), -np.inf)
            b = int(np.argmax(g))
            t_fresh.append(time.perf_counter() - t)
            ref_q.append(q)
            ref_picks.append(b)
            alive[b] = False
            A = _observe(A, int(cand[b]), s2)
        base = {"seed": seed, "n": n, "pool": int(cand.size), "steps": steps, "t_order": t_order}
        rows = [{**base, "method": "direct_fresh", "step_seconds": t_fresh,
                 "total_seconds": float(np.sum(t_fresh)), "picks": ref_picks}]  # fmt: skip

        # --- direct_carried: exact cold step + two solves per step ---
        t = time.perf_counter()
        lu = _factor(A0)
        q, d = exact_qd(lu, cand, batch)
        t_cold_dc = time.perf_counter() - t
        t_dc, A, alive, picks, drift = [], A0, np.ones(cand.size, bool), [], 0.0
        for k in range(steps):
            t = time.perf_counter()
            if k > 0:
                lu = _factor(A)  # A_k; the k = 0 factor comes from the cold step
            g = np.where(alive, q / (s2 + d), -np.inf)
            drift = max(drift, float(np.max(np.abs(q - ref_q[k]) / ref_q[k])))  # untimed-cheap
            b = int(np.argmax(g))
            j = int(cand[b])
            if k < steps - 1:  # v = C_k e_j, u = C_k v on the PRE-observation matrix
                v, u = _two_solves(lu, j, n)
                dd, dq = carry_delta(v[cand], u[cand], float(d[b]), float(v @ v), s2)
                d, q = d + dd, q + dq
            alive[b] = False
            A = _observe(A, j, s2)
            t_dc.append(time.perf_counter() - t + (t_cold_dc if k == 0 else 0.0))
            picks.append(b)
        rows.append({**base, "method": "direct_carried", "step_seconds": t_dc,
                     "total_seconds": float(np.sum(t_dc)), "picks": picks,
                     "carried_q_max_rel_drift": drift})  # fmt: skip

        # --- selinv_carried: 069 cold bounds, intervals shifted exactly per step ---
        res = carried_selinv_greedy(A0, cand, s2, steps, float(prob.lam_floor), sc, ref_q=ref_q)
        rows.append({**base, "method": "selinv_carried", "step_seconds": res["step_seconds"],
                     "total_seconds": float(np.sum(res["step_seconds"])), "picks": res["picks"],
                     "contenders": res["contenders"], "bound_violations": res["bound_violations"],
                     "t_cold_selinv": res["t_cold"], "backend": backend, "t_jit_warmup": t_warm,
                     "peak_rss_gb": _peak_rss_gb()})  # fmt: skip
        for r in rows:
            r["same_picks"] = r["picks"] == ref_picks
            r["ratio_vs_fresh"] = r["total_seconds"] / rows[0]["total_seconds"]
            r["ratio_vs_carried"] = r["total_seconds"] / rows[1]["total_seconds"]
            if (seed, r["method"]) not in done:
                append_jsonl(metrics, r)
            print(json.dumps({k: v for k, v in r.items() if k != "step_seconds"}), flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"), {"ok": True})
