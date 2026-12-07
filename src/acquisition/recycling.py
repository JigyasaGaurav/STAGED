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
Stall fallback (`stall_fallback: {max_iters: K}`, recycled_adaptive only): a warm step that is
still unresolved after K iterations per column under its own M resumes under the last cold
step's M (the hybrid's step-0 AMG hierarchy), so a near-tie cannot stall on Jacobi.
Adaptive cap (`stall_fallback: {mult: c, floor: F}` instead of max_iters): K_t = max(F, c x the
largest iters_max of the earlier warm steps that resolved without the fallback), so K follows
the problem's own warm-step scale instead of a constant tuned on one problem (stall_cap).
Adaptive polish (`adaptive_polish: {horizon, tol, margin, precond}`, recycled_adaptive only):
decide online, at the first warm step, whether to polish the stored columns to tol (default
winner_tol), from measured quantities only: this step's wall above the check floor (the saving
per remaining step) vs the cold step's convergence rate extrapolated to tol (the cost). See
polish_decision. The polish uses the cold step's M by default and runs after the pick.

Cold polish (`cold_polish_tol`, recycled_adaptive only): on a cold step, once the pick is
certified, keep iterating every column to ||r_i|| <= tol. The pick is unchanged; later warm
starts inherit the extra accuracy (exact cold columns -> warm residuals are only the
Sherman-Morrison residual of the refined winner, r_i' = r_i - gamma_i r_b).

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
    PRECOND_MATVEC_COST,
    Elimination,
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
    M = build_preconditioner(cfg["precond"], A) if M is None else M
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
            M = build_preconditioner(cfg["precond"], prob.A)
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
        X[:, jb], R[:, jb] = refine_column(old.A, X[:, jb], R[:, jb], b, cfg, work, M_old)
        den = prob.sigma2 + X[b, jb]
        # Exact sigma^2 + (s_b)_b >= sigma^2 + 1/A_bb; a warm value below this fraction of it
        # means the winner column is too inaccurate for gamma to be trusted: start cold.
        frac = float(cfg.get("min_den_fraction", 0.5))
        if not np.isfinite(den) or den < frac * (prob.sigma2 + 1.0 / old.A[b, b]):
            info["cold_reason"] = f"unsafe SM denominator {den:.3e}"
            return None, None, info
        mode = cfg.get("residual", "recompute")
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


def _polish(
    prob: GraphGPProblem,
    cfg: dict[str, Any],
    work: WorkCounter,
    X: np.ndarray,
    R: np.ndarray,
    M: Preconditioner,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Over-solve a cold step's columns to ||r_i|| <= tol AFTER the pick is certified.

    The pick is unchanged (it is already certified); only the iterates handed to the next
    step get more accurate, so later recycled warm starts begin closer to the solution.
    (X, R): eliminate's iterates and their true residuals, (n, m) each. Work is counted.
    """
    mv0, t = work.matvecs, time.perf_counter()
    Xp, Rp, n_capped, _, _ = uniform_solve(prob, {**cfg, "tol": tol}, work, X, R, M)
    return Xp, Rp, {"polish_matvecs": work.matvecs - mv0, "polish_capped": n_capped,
                    "polish_seconds": time.perf_counter() - t}  # fmt: skip


def polish_decision(
    remaining: int,
    step_seconds: float,
    step_matvecs: int,
    n_checks: int,
    cold_seconds: float,
    cold_res: float,
    tol: float,
    margin: float,
) -> tuple[bool, float, float]:
    """Online polish rule (adaptive_polish), decided at the first warm step.

    Saving per later step: the share of this step's wall above the check floor (one residual
    recompute per column), step_seconds * (matvecs - n_checks) / matvecs; a polished step sits
    at the floor (038). Polish cost: under linear convergence the cold step took cold_seconds
    to cut the residual from 1 to cold_res, so cutting it further to tol takes about
    cold_seconds * log(cold_res / tol) / log(1 / cold_res). Polish iff
    remaining * saving > margin * cost. Returns (polish, saving_per_step, cost).
    """
    excess = max(step_matvecs - n_checks, 0)
    saving = step_seconds * excess / step_matvecs if step_matvecs > 0 else 0.0
    if not 0.0 < cold_res < 1.0 or cold_res <= tol:
        return False, saving, 0.0  # already at tol (or no usable rate): nothing to buy
    cost = cold_seconds * np.log(cold_res / tol) / np.log(1.0 / cold_res)
    return bool(remaining * saving > margin * cost), saving, float(cost)


def stall_cap(sf: dict[str, Any], history: list[int]) -> int:
    """Per-column iteration cap K for stage 1 of the stall fallback.

    Fixed: sf = {max_iters: K}. Adaptive: sf = {mult: c, floor: F} gives
    K = max(F, ceil(c * max(history))) where history holds iters_max of earlier warm steps that
    resolved under their own M (K = F before any). The running max, not the median: about half
    of warm steps need 0 iterations (the warm start alone certifies), so a median collapses to F.
    """
    if "max_iters" in sf:
        if "mult" in sf or "floor" in sf:
            raise ValueError("stall_fallback: give max_iters or mult/floor, not both")
        k = int(sf["max_iters"])
    else:
        c, floor = float(sf.get("mult", 2.0)), int(sf.get("floor", 50))
        if c <= 0:
            raise ValueError("stall_fallback.mult must be > 0")
        k = max(floor, int(np.ceil(c * max(history, default=0))))
    if k < 1:
        raise ValueError("stall_fallback cap must be >= 1")
    return k


class RecycledAdaptive:
    """Certified elimination per step, warm-started from recycled iterates."""

    def __init__(self) -> None:
        self.rec = Recycler()
        self.step = 0  # calls so far (greedy step index of this call)
        # adaptive_polish state, reset at every cold step
        self.cold_seconds = 0.0
        self.cold_res = 1.0
        self.M_cold: Preconditioner | None = None
        self.decided = True
        self.M_first: Preconditioner | None = None  # M of the last cold step (stall_fallback)
        self.warm_iters: list[int] = []  # iters_max of resolved warm steps (adaptive stall cap)

    def _eliminate(
        self,
        prob: GraphGPProblem,
        cfg: dict[str, Any],
        work: WorkCounter,
        X0: np.ndarray | None,
        R0: np.ndarray | None,
        M: Preconditioner,
        info: dict[str, Any],
    ) -> tuple[Elimination, float]:
        """eliminate, with the optional stall fallback (cfg `stall_fallback: {max_iters: K}`).

        Warm steps only: the elimination runs with a per-column cap of K iterations under this
        step's M (e.g. Jacobi). If it ends cap_unresolved, it resumes from its iterates and true
        residuals under the last cold step's M (e.g. the AMG hierarchy built on A_0; still SPD
        and spectrally equivalent for A_t >= A_0, see the module docstring) with the full
        max_iters. The certificate never uses M, so the pick stays exactly as safe; intervals
        are re-evaluated from the carried residuals. Returns (elimination, extra work_equiv):
        the fallback's preconditioner applies are of the cold kind, counted here.
        """
        sf = cfg.get("stall_fallback")
        Mf = self.M_first
        if sf is None or not info["warm"] or Mf is None or Mf.name == M.name:
            return eliminate(prob, cfg, work, X0, R0, M), 0.0
        k = stall_cap(sf, self.warm_iters)
        el = eliminate(prob, {**cfg, "max_iters": k}, work, X0, R0, M)
        info["stall_fallback"] = el.status == "cap_unresolved"
        info["stall_cap"] = k
        if not info["stall_fallback"]:
            self.warm_iters.append(int(el.iters.max()))
            return el, 0.0
        fw = WorkCounter()
        t = time.perf_counter()
        el2 = eliminate(prob, cfg, fw, el.X, el.R, Mf)
        work.matvecs += fw.matvecs
        work.check_matvecs += fw.check_matvecs
        info.update(fallback_matvecs=fw.matvecs, fallback_precond_applies=fw.precond_applies,
                    fallback_seconds=time.perf_counter() - t, fallback_kind=Mf.name,
                    fallback_stage1_iters_max=int(el.iters.max()))  # fmt: skip
        # Iterations per column across both stages (iters_max/mean in the record).
        el2.iters = el2.iters + el.iters
        el2.rounds += el.rounds
        return el2, float(PRECOND_MATVEC_COST[Mf.name] * fw.precond_applies)

    def __call__(self, prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
        t0 = time.perf_counter()
        work = WorkCounter()
        cfg = self.rec.step_cfg(cfg)
        X0, R0, info = self.rec.warm_start(prob, cfg, work)
        M, pinfo = self.rec.preconditioner(prob, cfg)
        info.update(pinfo)
        if not info["warm"]:
            self.M_first = M
            self.warm_iters = []  # new cold start: the warm-step scale starts over
        el, extra_equiv = self._eliminate(prob, cfg, work, X0, R0, M, info)
        X, R = el.X, el.R
        tol = cfg.get("cold_polish_tol")
        if tol is not None and not info["warm"]:
            X, R, pinfo = _polish(prob, cfg, work, X, R, M, float(tol))
            info.update(pinfo)
        ap = cfg.get("adaptive_polish")
        if ap is not None:
            X, R, ap_equiv = self._adaptive_polish(prob, cfg, ap, work, X, R, M, info, t0)
            extra_equiv += ap_equiv
        self.rec.store(prob, X, R)
        info["n_iterated"] = int((el.iters > 0).sum())
        self.step += 1
        sel = adaptive_selection(prob, cfg, el, work, t0, info)
        sel.work["work_equiv"] += extra_equiv
        return sel

    def _adaptive_polish(
        self,
        prob: GraphGPProblem,
        cfg: dict[str, Any],
        ap: dict[str, Any],
        work: WorkCounter,
        X: np.ndarray,
        R: np.ndarray,
        M: Preconditioner,
        info: dict[str, Any],
        t0: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Cold step: record its rate and M. First warm step: apply polish_decision once.

        ap: {horizon: total greedy steps, tol (default winner_tol), margin (1.0),
        precond: cold | step}. "cold" polishes with the cold step's M (built on A_0; still an
        SPD preconditioner for A_t >= A_0, 036). Returns (X, R, extra work_equiv): the polish's
        preconditioner applies are of the cold kind, not this step's, so they are added here.
        """
        tol = float(ap.get("tol", cfg.get("winner_tol", 1e-8)))
        if not info["warm"]:
            self.cold_seconds = time.perf_counter() - t0 - info["precond_setup_seconds"]
            self.cold_res = float(np.median(np.linalg.norm(R, axis=0)))
            self.M_cold, self.decided = M, False
            return X, R, 0.0
        if self.decided:
            return X, R, 0.0
        self.decided = True
        remaining = int(ap["horizon"]) - self.step - 1  # steps after this one
        go, saving, cost = polish_decision(
            remaining, time.perf_counter() - t0, work.matvecs, int(prob.candidates.size),
            self.cold_seconds, self.cold_res, tol, float(ap.get("margin", 1.0)),
        )  # fmt: skip
        info.update(ap_polish=go, ap_saving_est=saving, ap_cost_est=cost,
                    ap_remaining=remaining, ap_cold_res=self.cold_res)  # fmt: skip
        if not go:
            return X, R, 0.0
        Mp = self.M_cold if ap.get("precond", "cold") == "cold" else M
        pw = WorkCounter()
        X, R, pinfo = _polish(prob, cfg, pw, X, R, Mp, tol)
        info.update(pinfo)
        work.matvecs += pw.matvecs
        work.check_matvecs += pw.check_matvecs
        info["polish_precond_applies"] = pw.precond_applies
        return X, R, float(PRECOND_MATVEC_COST[Mp.name] * pw.precond_applies)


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
