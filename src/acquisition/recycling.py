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

Frozen preconditioner (method cfg `precond.freeze: true`): the preconditioner M built on the
first step's matrix A_0 is reused at every later step instead of being rebuilt on A_t. Since
A_t = A_0 + sigma^-2 U U^T (U: unit columns of the nodes picked since step 0),
    A_0 <= A_t <= (1 + theta_t) A_0,   theta_t = sigma^-2 lam_max(U^T A_0^-1 U),
so the spectrum of M^-1 A_t lies in [lam_min(M^-1 A_0), (1 + theta_t) lam_max(M^-1 A_0)]: the
condition number grows by at most (1 + theta_t). The certificate never uses M (true residuals
of A_t and lam_floor of A_t), so freezing changes cost only, never correctness.
Warm preconditioner (`precond.warm: {kind: ...}`): every step after the first uses this
preconditioner config instead (e.g. AMG for the cold first step, Jacobi once warm starts
leave only the error the previous step could not see). Work is counted with the kind used.

Methods (one instance per (sweep point, seed); call once per greedy step, in order):
- recycled_adaptive: certified elimination warm-started from recycled iterates.
- recycled_uniform:  uniform-tolerance PCG warm-started the same way (heuristic baseline).
- woodbury_direct:   one sparse LU at the first step, exact Sherman-Morrison updates after.
- woodbury_compressed: same, but keeps only the (m, m) target Gram and candidate rows.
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
from src.solvers.preconditioners import Preconditioner, build_preconditioner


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
    A: Any,
    x: np.ndarray,
    r: np.ndarray,
    i: int,
    cfg: dict[str, Any],
    work: WorkCounter,
    M: Preconditioner | None = None,
    coords: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """PCG on A x = e_i from (x, r) until the TRUE residual norm <= cfg winner_tol.

    Returns the refined (x, r), r recomputed as e_i - A x. tol <= 0 returns the input.
    M: prebuilt preconditioner (None: build one on A).
    """
    tol, cap, chunk = float(cfg.get("winner_tol", 0.0)), int(cfg["max_iters"]), int(cfg["chunk"])
    if tol <= 0.0 or np.linalg.norm(r) <= tol:
        return x, r
    e = np.zeros((x.size, 1))
    e[i, 0] = 1.0
    M = build_preconditioner(cfg["precond"], A, coords) if M is None else M
    solver = BlockPCG(A, e, M, work, x[:, None], r[:, None])
    col = np.zeros(1, dtype=int)
    rt = r[:, None]
    while solver.iters[0] < cap and not solver.done[0]:
        solver.step(col, chunk)
        _, rt = solver.true_residual(col, e)
        if np.linalg.norm(rt) <= tol:
            break
    return solver.X[:, 0].copy(), rt[:, 0]


class Recycler:
    """Holds the previous step's (problem, X, R, M) and maps them onto the next problem."""

    def __init__(self) -> None:
        self.prev: GraphGPProblem | None = None
        self.X: np.ndarray | None = None
        self.R: np.ndarray | None = None
        self.M_last: Preconditioner | None = None  # M used at the previous step (on prev.A)
        self.M_frozen: Preconditioner | None = None
        self.frozen_obs: np.ndarray | None = None  # observed set of A_0 when M was frozen
        self.frozen_n = -1

    def step_cfg(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """The method config for this step: precond.warm replaces precond after the first step."""
        warm = cfg["precond"].get("warm")
        return cfg if warm is None or self.prev is None else {**cfg, "precond": dict(warm)}

    def preconditioner(
        self, prob: GraphGPProblem, cfg: dict[str, Any]
    ) -> tuple[Preconditioner, dict[str, Any]]:
        """M for this step and its setup cost. Call after warm_start (which uses M_last).

        precond.freeze true: reuse the M built at the first step while the observed set only
        grows (then A_0 <= A_t, module docstring); any other change rebuilds and re-freezes.
        """
        freeze = bool(cfg["precond"].get("freeze", False))
        valid = (
            freeze
            and self.M_frozen is not None
            and self.M_frozen.name == cfg["precond"]["kind"]
            and self.frozen_n == prob.n
            and np.isin(self.frozen_obs, prob.observed).all()
        )
        if valid:
            M, built, sec = self.M_frozen, False, 0.0
        else:
            t = time.perf_counter()
            M = build_preconditioner(cfg["precond"], prob.A, prob.coords)
            built, sec = True, time.perf_counter() - t
            if freeze:
                self.M_frozen, self.frozen_obs, self.frozen_n = M, prob.observed.copy(), prob.n
        self.M_last = M
        return M, {"precond_built": built, "precond_setup_seconds": sec,
                   "precond_kind": M.name}  # fmt: skip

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
        # Winner refinement on the OLD matrix with the M used there (built on old.A or frozen)
        # if it is of this step's kind; otherwise build this step's kind on old.A.
        M_old = self.M_last
        if M_old is None or M_old.name != cfg["precond"]["kind"]:
            M_old = None
        X[:, jb], R[:, jb] = refine_column(
            old.A, X[:, jb], R[:, jb], b, cfg, work, M_old, old.coords
        )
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
        cfg = self.rec.step_cfg(cfg)
        X0, R0, info = self.rec.warm_start(prob, cfg, work)
        M = None
        if cfg.get("precision", "float64") != "mixed":
            M, pinfo = self.rec.preconditioner(prob, cfg)
            info.update(pinfo)
        elif cfg["precond"].get("freeze"):
            raise ValueError("a frozen preconditioner is only supported in float64")
        el = eliminate(prob, cfg, work, X0, R0, M)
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
        cfg = self.rec.step_cfg(cfg)
        X0, R0, info = self.rec.warm_start(prob, cfg, work)
        M, pinfo = self.rec.preconditioner(prob, cfg)
        info.update(pinfo)
        X, R, capped, iters, state_bytes = uniform_solve(prob, cfg, work, X0, R0, M)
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


def _next_step_column(old: GraphGPProblem | None, prob: GraphGPProblem) -> tuple[int, int] | None:
    """(jb, b) if prob is old after observing old.candidates[jb] = b, else None (refactor)."""
    if (
        old is None
        or prob.observed.size != old.observed.size + 1
        or not np.array_equal(prob.observed[:-1], old.observed)
    ):
        return None
    b = int(prob.observed[-1])
    hit = np.flatnonzero(old.candidates == b)
    if hit.size != 1 or not np.array_equal(old.candidates[old.candidates != b], prob.candidates):
        return None
    return int(hit[0]), b


def sm_gram_update(
    G: np.ndarray, Sc: np.ndarray, jb: int, sigma2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sherman-Morrison on the compressed Woodbury state, dropping column jb.

    G = S_T^T S_T (m, m) and Sc = S[cand, :] (m, m) for S = A^{-1}[:, cand].
    With S' = S[:, keep] - x_b gamma^T, gamma = Sc[jb, keep] / (sigma2 + Sc[jb, jb]):
        Sc' = Sc[keep, keep] - Sc[keep, jb] gamma^T
        G'  = G[keep, keep] - g gamma^T - gamma g^T + G[jb, jb] gamma gamma^T,  g = G[keep, jb].
    (m, m) -> (m-1, m-1) each, O(m^2) flops; exact in exact arithmetic.
    """
    keep = np.arange(G.shape[0]) != jb
    gamma = Sc[jb, keep] / (sigma2 + Sc[jb, jb])  # (m-1,)
    Scn = Sc[np.ix_(keep, keep)] - np.outer(Sc[keep, jb], gamma)  # (m-1, m-1)
    g = G[keep, jb]  # (m-1,)
    Gn = (G[np.ix_(keep, keep)] - np.outer(g, gamma) - np.outer(gamma, g)
          + G[jb, jb] * np.outer(gamma, gamma))  # fmt: skip
    return Gn, Scn


class WoodburyDirect:
    """Factor once at the first step; afterwards update the exact columns by
    Sherman-Morrison (O(n m) per step, no refactorization). Strong direct baseline."""

    compressed = False

    def __init__(self) -> None:
        self.prev: GraphGPProblem | None = None
        self.S: np.ndarray | None = None  # (n, m) columns (full variant)
        self.G: np.ndarray | None = None  # (m, m) target Gram (compressed variant)
        self.Sc: np.ndarray | None = None  # (m, m) candidate rows (compressed variant)
        self.factor_nnz = 0
        self.last_scores: np.ndarray | None = None

    def _setup(self, S: np.ndarray, prob: GraphGPProblem) -> float:
        """Store the state built from fresh columns S (n, m); return its extra flops."""
        if not self.compressed:
            self.S = S
            return 0.0
        ST = S[prob.targets, :]  # (t, m)
        self.G = ST.T @ ST  # (m, m)
        self.Sc = S[prob.candidates, :]  # (m, m)
        return 2.0 * ST.shape[0] * S.shape[1] ** 2

    def _update(self, jb: int, b: int, sigma2: float) -> float:
        """Rank-1 update of the state; return its flops."""
        if not self.compressed:
            self.S, _ = sm_recycle(self.S, None, jb, b, sigma2)
            return 2.0 * self.S.size  # one outer product, ~2 n m flops
        self.G, self.Sc = sm_gram_update(self.G, self.Sc, jb, sigma2)
        return 8.0 * self.G.size  # three outer products on G, one on Sc

    def _scores(self, prob: GraphGPProblem) -> np.ndarray:
        if not self.compressed:
            return exact_scores(self.S, prob.candidates, prob.targets, prob.sigma2)
        return np.diag(self.G) / (prob.sigma2 + np.diag(self.Sc))  # (m,)

    def _state_bytes(self) -> int:
        arrs = (self.G, self.Sc) if self.compressed else (self.S,)
        return int(sum(a.nbytes for a in arrs))

    def __call__(self, prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
        t0 = time.perf_counter()
        factor_seconds, count_seconds, S, peak_extra = 0.0, 0.0, None, 0
        nxt = _next_step_column(self.prev, prob)
        refactored = nxt is None
        if not refactored:
            factor_flops = 0.0
            step_flops = self._update(*nxt, prob.sigma2)
        else:
            fac = factorize(prob.A, cfg["ordering"], prob.coords, int(cfg.get("nd_leaf", 2)))
            S = fac.solve_columns(prob.n, prob.candidates, int(cfg["batch"]))  # (n, m)
            self.factor_nnz, factor_seconds = fac.factor_nnz, fac.setup_seconds
            # Cholesky-model flops (012): factor once + one dense-RHS solve per candidate. The
            # dense-RHS count over-states unit-vector solves; factor_flops alone is a lower bound.
            m = prob.candidates.size
            factor_flops = fac.chol_factor_flops
            step_flops = factor_flops + fac.chol_solve_flops_per_rhs * m + self._setup(S, prob)
            count_seconds = fac.count_seconds
            peak_extra = S.nbytes if self.compressed else 0  # S lives only during setup
        self.prev = prob
        g = self._scores(prob)
        self.last_scores = g  # exact scores over prob.candidates; lets acquire use it as referee
        return Selection(
            method=cfg["name"],
            chosen=int(prob.candidates[np.argmax(g)]),
            status="exact",
            wall_seconds=time.perf_counter() - t0 - count_seconds,  # minus flop bookkeeping
            work={"matvecs": 0, "check_matvecs": 0, "precond_applies": 0, "work_equiv": 0.0},
            peak_state_bytes=self.factor_nnz * 12 + self._state_bytes() + peak_extra,
            extra={"factor_nnz": self.factor_nnz, "refactored": refactored,
                   "factor_seconds": factor_seconds,
                   "chol_flops": step_flops, "chol_factor_flops": factor_flops},
        )  # fmt: skip


class WoodburyCompressed(WoodburyDirect):
    """Woodbury with an O(m^2) state: the target Gram G = S_T^T S_T and candidate rows
    S[cand, :] are all the scores need, so each greedy step costs O(m^2), not O(n m)."""

    compressed = True


STATEFUL = {
    "recycled_adaptive": RecycledAdaptive,
    "recycled_uniform": RecycledUniform,
    "woodbury_direct": WoodburyDirect,
    "woodbury_compressed": WoodburyCompressed,
}
