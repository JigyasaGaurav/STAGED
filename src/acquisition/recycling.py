"""Greedy steps that recycle the previous step's solves (stateful selection methods).

After node b is observed, A' = A + sigma^-2 e_b e_b^T. For INEXACT columns x_i with true
residuals r_i = e_i - A x_i (old matrix), set
    gamma_i = (x_i)_b / (sigma^2 + (x_b)_b),      x_i' = x_i - gamma_i x_b.
Then the residual for the NEW matrix is exactly
    r_i' = e_i - A' x_i' = r_i - gamma_i r_b,
because the e_b terms cancel: gamma_i (1 + sigma^-2 (x_b)_b) - sigma^-2 (x_i)_b = 0.
With exact columns this is the Sherman-Morrison update of A^-1. No submodularity is
assumed: the recycled (x_i', r_i') is just a warm start whose certified interval is
computed from scratch for A', so certification is exactly as safe as from a cold start.

The winner's residual r_b pollutes every recycled residual, so column b is first refined
on the OLD matrix to ||r_b|| <= winner_tol (work counted in the new step). Recycled columns
whose residual norm exceeds 1 (worse than the zero start, ||e_i|| = 1) are reset to zero.

Methods (one instance per (sweep point, seed); call once per greedy step, in order):
- recycled_adaptive: certified elimination warm-started from recycled iterates.
- recycled_uniform:  uniform-tolerance PCG warm-started the same way (heuristic baseline).
- woodbury_direct:   one sparse LU at the first step, exact Sherman-Morrison updates after.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.acquisition.bounds import exact_scores, point_scores
from src.acquisition.selectors import (
    Selection,
    _unit_rhs,
    _with_equiv,
    adaptive_selection,
    eliminate,
    uniform_solve,
)
from src.gp.model import GraphGPProblem
from src.solvers.direct import factorize
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import build_preconditioner


def sm_recycle(
    X: np.ndarray, R: np.ndarray | None, jb: int, b: int, sigma2: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map (iterates, true residuals) for A onto A + sigma^-2 e_b e_b^T, dropping column jb.

    X, R: (n, m) -> (n, m - 1) each (R None: iterates only, e.g. exact columns).
    Exact in exact arithmetic (module docstring).
    """
    keep = np.arange(X.shape[1]) != jb
    gamma = X[b, keep] / (sigma2 + X[b, jb])  # (m-1,)
    Xn = X[:, keep] - np.outer(X[:, jb], gamma)  # (n, m-1)
    Rn = None if R is None else R[:, keep] - np.outer(R[:, jb], gamma)  # (n, m-1)
    return Xn, Rn


def refine_column(
    A: Any, x: np.ndarray, r: np.ndarray, i: int, cfg: dict[str, Any], work: WorkCounter
) -> tuple[np.ndarray, np.ndarray]:
    """PCG on A x = e_i from (x, r) until the TRUE residual norm <= cfg winner_tol.

    Returns the refined (x, r), r recomputed as e_i - A x. tol <= 0 returns the input.
    """
    tol, cap, chunk = float(cfg.get("winner_tol", 0.0)), int(cfg["max_iters"]), int(cfg["chunk"])
    if tol <= 0.0 or np.linalg.norm(r) <= tol:
        return x, r
    e = np.zeros((x.size, 1))
    e[i, 0] = 1.0
    solver = BlockPCG(A, e, build_preconditioner(cfg["precond"], A), work,
                      x[:, None], r[:, None])  # fmt: skip
    col = np.zeros(1, dtype=int)
    rt = r[:, None]
    while solver.iters[0] < cap and not solver.done[0]:
        solver.step(col, chunk)
        _, rt = solver.true_residual(col, e)
        if np.linalg.norm(rt) <= tol:
            break
    return solver.X[:, 0].copy(), rt[:, 0]


class Recycler:
    """Holds the previous step's (problem, X, R) and maps them onto the next problem."""

    def __init__(self) -> None:
        self.prev: GraphGPProblem | None = None
        self.X: np.ndarray | None = None
        self.R: np.ndarray | None = None

    def store(self, prob: GraphGPProblem, X: np.ndarray, R: np.ndarray) -> None:
        self.prev, self.X, self.R = prob, X, R

    def warm_start(
        self, prob: GraphGPProblem, cfg: dict[str, Any], work: WorkCounter
    ) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
        """(X0, R0, info) aligned with prob.candidates; (None, None, info) = start cold."""
        info: dict[str, Any] = {"warm": False, "cold_reason": "", "n_reset": 0,
                                "certificate": "verified"}  # fmt: skip
        old = self.prev
        if old is None:
            info["cold_reason"] = "first step"
            return None, None, info
        ok = prob.observed.size == old.observed.size + 1 and np.array_equal(
            prob.observed[:-1], old.observed
        )
        b = int(prob.observed[-1]) if ok else -1
        hit = np.flatnonzero(old.candidates == b)
        if not ok or hit.size != 1 or not np.array_equal(old.candidates[old.candidates != b],
                                                         prob.candidates):  # fmt: skip
            info["cold_reason"] = "state mismatch"
            return None, None, info
        jb = int(hit[0])
        X, R = self.X.copy(), self.R.copy()  # (n, m_old) each
        X[:, jb], R[:, jb] = refine_column(old.A, X[:, jb], R[:, jb], b, cfg, work)
        den = prob.sigma2 + X[b, jb]
        # Exact sigma^2 + (s_b)_b >= sigma^2 + 1/A_bb; a warm value below this fraction of it
        # means the winner column is too inaccurate for gamma to be trusted: start cold.
        frac = float(cfg.get("min_den_fraction", 0.5))
        if not np.isfinite(den) or den < frac * (prob.sigma2 + 1.0 / old.A[b, b]):
            info["cold_reason"] = f"unsafe SM denominator {den:.3e}"
            return None, None, info
        mode = cfg.get("residual", "recompute")
        if cfg.get("fp_safe", False) and mode != "recompute":
            # The rounding bound (R) is for a residual computed as fl(e - fl(A x)).
            raise ValueError("fp_safe needs residual: recompute")
        X0, R0 = sm_recycle(X, R if mode == "closed_form" else None, jb, b, prob.sigma2)
        if mode == "recompute":
            # The certificate must rest on a true residual, not on a recursion that
            # accumulates rounding over steps: one product per column, counted as checks.
            R0 = _unit_rhs(prob.n, prob.candidates) - prob.A @ X0
            work.matvecs += X0.shape[1]
            work.check_matvecs += X0.shape[1]
        elif mode != "closed_form":
            raise ValueError(f"unknown residual mode: {mode!r}")
        worse = np.linalg.norm(R0, axis=0) > 1.0  # zero start has ||e_i|| = 1
        if worse.any():
            X0[:, worse] = 0.0
            R0[:, worse] = _unit_rhs(prob.n, prob.candidates[worse])
        # closed_form intervals rest on a recursion, not a recomputed residual: not a certificate.
        info.update(warm=True, n_reset=int(worse.sum()),
                    certificate="verified" if mode == "recompute" else "unverified",
                    warm_res_median=float(np.median(np.linalg.norm(R0, axis=0))))  # fmt: skip
        return X0, R0, info


class RecycledAdaptive:
    """Certified elimination per step, warm-started from recycled iterates."""

    def __init__(self) -> None:
        self.rec = Recycler()

    def __call__(self, prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
        t0 = time.perf_counter()
        work = WorkCounter()
        X0, R0, info = self.rec.warm_start(prob, cfg, work)
        el = eliminate(prob, cfg, work, X0, R0)
        self.rec.store(prob, el.X, el.R)
        info["n_iterated"] = int((el.iters > 0).sum())
        return adaptive_selection(prob, cfg, el, work, t0, info)


class RecycledUniform:
    """Uniform-tolerance PCG per step, warm-started the same way. No certificate."""

    def __init__(self) -> None:
        self.rec = Recycler()

    def __call__(self, prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
        t0 = time.perf_counter()
        work = WorkCounter()
        X0, R0, info = self.rec.warm_start(prob, cfg, work)
        X, R, capped, iters, state_bytes = uniform_solve(prob, cfg, work, X0, R0)
        self.rec.store(prob, X, R)
        g = point_scores(X, prob.candidates, prob.targets, prob.sigma2)
        return Selection(
            method=cfg["name"],
            chosen=int(prob.candidates[np.argmax(g)]),
            status="converged" if capped == 0 else "cap_partial",
            wall_seconds=time.perf_counter() - t0,
            work=_with_equiv(work, cfg["precond"]["kind"]),
            peak_state_bytes=state_bytes,
            extra={"tol": float(cfg["tol"]), "n_capped": capped,
                   "iters_mean": float(iters.mean()), **info},
        )  # fmt: skip


class WoodburyDirect:
    """Factor once at the first step; afterwards update the exact columns by
    Sherman-Morrison (O(n m) per step, no refactorization). Strong direct baseline."""

    def __init__(self) -> None:
        self.prev: GraphGPProblem | None = None
        self.S: np.ndarray | None = None
        self.factor_nnz = 0
        self.last_scores: np.ndarray | None = None

    def __call__(self, prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
        t0 = time.perf_counter()
        factor_seconds, refactored, count_seconds = 0.0, True, 0.0
        old = self.prev
        if (
            old is not None
            and prob.observed.size == old.observed.size + 1
            and np.array_equal(prob.observed[:-1], old.observed)
        ):
            b = int(prob.observed[-1])
            hit = np.flatnonzero(old.candidates == b)
            if hit.size == 1 and np.array_equal(old.candidates[old.candidates != b],
                                                prob.candidates):  # fmt: skip
                self.S, _ = sm_recycle(self.S, None, int(hit[0]), b, prob.sigma2)
                refactored = False
                # Rank-1 update of the (n, m) column block: one outer product, ~2 n m flops.
                step_flops, factor_flops = 2.0 * self.S.size, 0.0
        if refactored:
            fac = factorize(prob.A, cfg["ordering"], prob.coords, int(cfg.get("nd_leaf", 2)))
            self.S = fac.solve_columns(prob.n, prob.candidates, int(cfg["batch"]))  # (n, m)
            self.factor_nnz, factor_seconds = fac.factor_nnz, fac.setup_seconds
            # Cholesky-model flops (012): factor once + one dense-RHS solve per candidate. The
            # dense-RHS count over-states unit-vector solves; factor_flops alone is a lower bound.
            m = prob.candidates.size
            factor_flops = fac.chol_factor_flops
            step_flops = factor_flops + fac.chol_solve_flops_per_rhs * m
            count_seconds = fac.count_seconds
        self.prev = prob
        g = exact_scores(self.S, prob.candidates, prob.targets, prob.sigma2)
        self.last_scores = g  # exact scores over prob.candidates; lets acquire use it as referee
        return Selection(
            method=cfg["name"],
            chosen=int(prob.candidates[np.argmax(g)]),
            status="exact",
            wall_seconds=time.perf_counter() - t0 - count_seconds,  # minus flop bookkeeping
            work={"matvecs": 0, "check_matvecs": 0, "precond_applies": 0, "work_equiv": 0.0},
            peak_state_bytes=self.factor_nnz * 12 + self.S.nbytes,
            extra={"factor_nnz": self.factor_nnz, "refactored": refactored,
                   "factor_seconds": factor_seconds,
                   "chol_flops": step_flops, "chol_factor_flops": factor_flops},
        )  # fmt: skip


STATEFUL = {
    "recycled_adaptive": RecycledAdaptive,
    "recycled_uniform": RecycledUniform,
    "woodbury_direct": WoodburyDirect,
}
