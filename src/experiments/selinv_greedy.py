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
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.acquisition.screening import bucket_q_bracket, bucket_rhs, is_m_matrix, screened_argmax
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


def _two_solves(
    lu: Any, j: int, n: int, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, float]:
    """v = C e_j, u = C W v, gamma = v'W v on the current factor; W = diag(mask) (None: I)."""
    e = np.zeros(n)
    e[j] = 1.0
    v = lu.solve(e)  # (n,)
    wv = v if mask is None else np.where(mask, v, 0.0)
    return v, lu.solve(wv), float(wv @ v)


def _collapse(
    idx: np.ndarray,
    sel: np.ndarray,
    lu: Any,
    cand: np.ndarray,
    mask: np.ndarray | None,
    batch: int,
    s2: float,
    lo: np.ndarray,
    hi: np.ndarray,
    known: np.ndarray,
) -> np.ndarray:
    """Exact scores of pool entries sel[idx]; collapses their intervals in place (lo = hi = q)."""
    pos = sel[idx]
    qc, dc = exact_qd(lu, cand[pos], batch, mask)
    lo[pos], hi[pos] = qc, qc  # exact now; carried exactly from here on
    known[pos] = True
    return qc / (s2 + dc)


def _cold_bracket(
    A0: sp.csc_matrix,
    lu0: Any,
    cand: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None,
    lam0: float,
    sc: dict[str, Any],
    backend: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Cold-step bracket lo <= q <= hi and exact d = C_ii on cand (m,), plus diagnostics.

    All targets (mask None): 069 shifted-diagonal bounds (3 LDL' + Takahashi).
    Region targets: d from one LDL' + Takahashi; q bracket from k positive-bucket solves on lu0
    (060 upper bound, Cauchy-Schwarz lower bound), lower bound also >= d_i^2 for i in T.
    """
    margin = float(sc.get("fp_margin", 1e-8))
    c0 = selected_inverse_diag(*ldl_natural(A0), backend=backend)
    d = c0[cand].copy()
    if mask is None:
        h = float(sc["h_frac"]) * lam0
        eye = sp.identity(A0.shape[0], format="csc")
        cm = selected_inverse_diag(*ldl_natural(A0 - h * eye), backend=backend)
        cp = selected_inverse_diag(*ldl_natural(A0 + h * eye), backend=backend)
        qlo, qhi = shifted_q_bounds(cm[cand], cp[cand], h, lam0)
        info: dict[str, Any] = {"bracket": "shifted"}
    else:
        if not is_m_matrix(A0):
            raise ValueError("bucket bracket needs an M-matrix A (A^-1 >= 0)")
        H = bucket_rhs(A0.shape[0], targets, int(sc["buckets"]), rng)  # (n, k)
        Z = lu0.solve(H)  # (n, k)
        qlo, qhi = bucket_q_bracket(Z[cand], H.sum(axis=0))
        qlo = np.where(mask[cand], np.maximum(qlo, d**2), qlo)  # q_i >= C_ii^2 when i in T
        info = {"bracket": "bucket", "buckets": int(H.shape[1])}
    # rounding pad (shifted: Q is a difference of two diagonals; bucket: solve round-off), carried
    pad = margin * qhi
    return qlo - pad, qhi + pad, d, info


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
    *,
    targets: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Score exact contenders and carry the gain intervals to the next step.

    Pass the permuted targets and mask for regional scoring. With carry_last, the
    returned intervals describe the final design and include the audit's upper gains.
    """
    n = A0.shape[0]
    batch = int(sc.get("batch", 256))
    backend = str(sc.get("backend", "dense"))
    if targets is None:
        targets = np.arange(n)
    if rng is None:
        rng = np.random.default_rng(0)
    # --- selinv_carried: cold bracket on q (069 shifted / 060 buckets), shifted exactly ---
    select, eval_batch = str(sc.get("select", "contenders")), int(sc.get("eval_batch", 64))
    t = time.perf_counter()
    lu0 = _factor(A0)
    lo, hi, d, info = _cold_bracket(A0, lu0, cand, targets, mask, lam0,
                                    sc, backend, rng)  # fmt: skip
    t_cold = time.perf_counter() - t
    known = np.zeros(cand.size, bool)  # interval collapsed to the exact q (carried exactly)
    t_sc, A, alive, picks, cont_n, eval_n = [], A0, np.ones(cand.size, bool), [], [], []
    viol = 0
    gains, topk = [], []
    for k in range(steps):
        t = time.perf_counter()
        lu = lu0 if k == 0 else _factor(A)  # A_k (exact solves and the update solves)
        glo = np.where(alive, lo / (s2 + d), -np.inf)
        ghi = np.where(alive, hi / (s2 + d), -np.inf)
        cont = np.flatnonzero(ghi >= glo.max())
        if carry_last:  # Bound the k-set optimum for the swap audit.
            remaining = ghi[alive]
            k_upper = min(steps, remaining.size)
            topk.append(float(np.sum(np.partition(remaining, -k_upper)[-k_upper:])))
        if ref_q is not None:
            rq = ref_q[k]
            viol += int(np.sum(alive & ((rq < lo * (1 - 1e-9)) | (rq > hi * (1 + 1e-9)))))
        exact = partial(_collapse, sel=cont, lu=lu, cand=cand, mask=mask, batch=batch,
                        s2=s2, lo=lo, hi=hi, known=known)  # fmt: skip

        if select == "lazy":  # 060 screened argmax over the contenders, exact ones first
            ub = ghi[cont].copy()
            kc = known[cont]
            init = None
            if kc.any():
                i0 = int(np.flatnonzero(kc)[np.argmax(ub[kc])])
                init = (i0, float(ub[i0]))
            ub[kc] = -np.inf
            ib, gain, n_eval = screened_argmax(ub, exact, eval_batch, init)
        else:  # 071: exact solves for every contender
            scores = exact(np.arange(cont.size))
            ib, n_eval = int(np.argmax(scores)), int(cont.size)
            gain = scores[ib]
        b = int(cont[ib])
        j = int(cand[b])
        if k < steps - 1 or carry_last:
            v, u, gam = _two_solves(lu, j, n, mask)
            dd, dq = carry_delta(v[cand], u[cand], float(d[b]), gam, s2)
            d, lo, hi = d + dd, lo + dq, hi + dq
        alive[b] = False
        A = _observe(A, j, s2)
        t_sc.append(time.perf_counter() - t + (t_cold if k == 0 else 0.0))
        cont_n.append(int(cont.size))
        eval_n.append(int(n_eval))
        picks.append(b)
        gains.append(float(gain))
    return {"picks": picks, "gains": gains, "step_seconds": t_sc, "t_cold": t_cold,
            "contenders": cont_n, "evaluated": eval_n, "bound_violations": viol,
            "lo": lo, "hi": hi, "d": d, "topk_upper": topk, "alive": alive,
            "A_final": A, "select": select, **info}  # fmt: skip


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
        n, s2 = prob.n, prob.sigma2
        t = time.perf_counter()
        perm = metis_nested_dissection(prob.A, **cfg.get("nd_metis", {}))  # new -> old
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        A0 = sp.csc_matrix(prob.A[perm][:, perm])
        cand = inv[prob.candidates]  # (m,) permuted ids
        targets = inv[prob.targets]  # (t,) permuted target ids
        mask = None
        if targets.size < n:  # region targets: W = diag(mask)
            mask = np.zeros(n, bool)
            mask[targets] = True
        t_order = time.perf_counter() - t

        # --- referee: fresh direct scoring every step (also gives exact q per step) ---
        A, alive, ref_q, ref_picks, t_fresh = A0, np.ones(cand.size, bool), [], [], []
        for _ in range(steps):
            t = time.perf_counter()
            lu = _factor(A)
            q, d = exact_qd(lu, cand, batch, mask)  # all pool columns (picked ones masked below)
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
        q, d = exact_qd(lu, cand, batch, mask)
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
                v, u, gam = _two_solves(lu, j, n, mask)
                dd, dq = carry_delta(v[cand], u[cand], float(d[b]), gam, s2)
                d, q = d + dd, q + dq
            alive[b] = False
            A = _observe(A, j, s2)
            t_dc.append(time.perf_counter() - t + (t_cold_dc if k == 0 else 0.0))
            picks.append(b)
        rows.append({**base, "method": "direct_carried", "step_seconds": t_dc,
                     "total_seconds": float(np.sum(t_dc)), "picks": picks,
                     "carried_q_max_rel_drift": drift})  # fmt: skip

        result = carried_selinv_greedy(
            A0, cand, s2, steps, float(prob.lam_floor), sc,
            ref_q=ref_q, targets=targets, mask=mask, rng=rng,
        )  # fmt: skip
        rows.append({**base, "method": "selinv_carried", "step_seconds": result["step_seconds"],
                     "total_seconds": float(np.sum(result["step_seconds"])),
                     "picks": result["picks"],
                     "contenders": result["contenders"], "evaluated": result["evaluated"],
                     "bound_violations": result["bound_violations"],
                     "t_cold_selinv": result["t_cold"],
                     "backend": backend, "t_jit_warmup": t_warm, "select": result["select"],
                     "targets": int(targets.size), "bracket": result["bracket"],
                     **({"buckets": result["buckets"]} if "buckets" in result else {}),
                     "peak_rss_gb": _peak_rss_gb()})  # fmt: skip
        for r in rows:
            r["same_picks"] = r["picks"] == ref_picks
            r["ratio_vs_fresh"] = r["total_seconds"] / rows[0]["total_seconds"]
            r["ratio_vs_carried"] = r["total_seconds"] / rows[1]["total_seconds"]
            if (seed, r["method"]) not in done:
                append_jsonl(metrics, r)
            print(json.dumps({k: v for k, v in r.items() if k != "step_seconds"}), flush=True)
    write_json(run_dir / (f"done_{shard}.json" if shard else "done.json"), {"ok": True})
