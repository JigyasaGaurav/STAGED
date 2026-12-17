"""Methods that pick the next measurement for one greedy step.

- direct:        sparse LU factor, solve every candidate column, exact argmax.
- uniform_pcg:   PCG on every candidate to a fixed residual tolerance, plug-in argmax.
- fixed_budget:  PCG on every candidate for k iterations, plug-in argmax.
- adaptive:      PCG in chunks with certified intervals; retire dominated candidates and
                 stop once the winner is certified (or eps-certified, or a cap is hit).
All PCG methods share the preconditioner, zero initial guess, and candidate pool.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.acquisition.bounds import (
    abs_row_stats,
    exact_scores,
    gershgorin_floor,
    point_scores,
    residual_error_norm,
    score_intervals,
    score_intervals_fp,
)
from src.acquisition.global_bound import topk_sum
from src.gp.model import GraphGPProblem
from src.solvers.direct import factorize
from src.solvers.pcg import BlockPCG, WorkCounter, col_index, make_pcg
from src.solvers.preconditioners import Preconditioner, build_preconditioner


@dataclass
class Selection:
    method: str
    chosen: int  # node id
    status: str  # exact | converged | budget | certified | eps_certified | cap_*
    wall_seconds: float
    work: dict[str, int]
    peak_state_bytes: int
    extra: dict[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "chosen": int(self.chosen),
            "status": self.status,
            "wall_seconds": self.wall_seconds,
            "peak_state_bytes": self.peak_state_bytes,
            **self.work,
            **self.extra,
        }


# Cost of one single-column preconditioner application in sparse-matvec equivalents.
# Jacobi is a diagonal scale. SSOR is two triangular solves that together touch every
# nonzero of A once, about the cost of one matvec.
# Work of one preconditioner apply in fine-level matvec equivalents. amg: pyamg's measured
# V-cycle complexity is 2.9-3.1 on the 3D grids side 12-32 (022), so count 3.
PRECOND_MATVEC_COST = {"none": 0.0, "jacobi": 0.0, "ssor": 1.0, "amg": 3.0}


def _with_equiv(work: WorkCounter, precond_kind: str) -> dict[str, float]:
    d: dict[str, float] = dict(work.as_dict())
    cost = work.precond_cost if work.precond_cost >= 0.0 else PRECOND_MATVEC_COST[precond_kind]
    d["work_equiv"] = work.matvecs + cost * work.precond_applies
    d.update(work.precond_info)  # e.g. support: factor nnz/flops/seconds (setup, counted once)
    return d


def _unit_rhs(n: int, cand: np.ndarray) -> np.ndarray:
    E = np.zeros((n, cand.size))  # (n, m)
    E[cand, np.arange(cand.size)] = 1.0
    return E


def select_direct(prob: GraphGPProblem, cfg: dict[str, Any]) -> tuple[Selection, np.ndarray]:
    """Exact reference. Also returns the exact score vector over prob.candidates."""
    t0 = time.perf_counter()
    fac = factorize(
        prob.A,
        cfg["ordering"],
        prob.coords,
        int(cfg.get("nd_leaf", 2)),
        cfg.get("nd_spectral"),  # optional dict: dense_max, n_candidates, eig_solver
        cfg.get("nd_metis"),  # optional dict: seed, nseps, niter, ccorder
    )
    S = fac.solve_columns(prob.n, prob.candidates, int(cfg["batch"]))  # (n, m)
    g = exact_scores(S, prob.candidates, prob.targets, prob.sigma2)
    wall = time.perf_counter() - t0 - fac.count_seconds  # flop counting is not solver time
    sel = Selection(
        method=cfg["name"],
        chosen=int(prob.candidates[np.argmax(g)]),
        status="exact",
        wall_seconds=wall,
        work={"matvecs": 0, "check_matvecs": 0, "precond_applies": 0, "work_equiv": 0.0},
        peak_state_bytes=fac.factor_nnz * 12 + int(cfg["batch"]) * prob.n * 8,
        extra={
            "factor_nnz": fac.factor_nnz,
            "factor_ordering": fac.ordering,
            "factor_seconds": fac.setup_seconds,
            "factor_flops": fac.factor_flops,
            "solve_flops": fac.solve_flops_per_rhs * prob.candidates.size,
            "chol_nnz": fac.chol_nnz,
            "chol_solve_flops": fac.chol_solve_flops_per_rhs * prob.candidates.size,
            "chol_factor_flops": fac.chol_factor_flops,
            "solves": int(prob.candidates.size),
            **({"sep_by_depth": fac.sep_by_depth} if fac.sep_by_depth is not None else {}),
        },
    )
    return sel, g


def uniform_solve(
    prob: GraphGPProblem,
    cfg: dict[str, Any],
    work: WorkCounter,
    X0: np.ndarray | None = None,
    R0: np.ndarray | None = None,
    M: Preconditioner | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int]:
    """Run each column until the recursive AND true residual norms are <= tol.

    Optional warm start (X0, R0 = E - A X0). Returns (X, R, n_capped, iters, state_bytes);
    R is the true residual of converged columns and the recursive one of capped columns
    (used only as a warm-start value, never certified).
    M: prebuilt preconditioner (None: build one on prob.A).
    """
    n, cand = prob.n, prob.candidates
    tol, cap = float(cfg["tol"]), int(cfg["max_iters"])
    E = _unit_rhs(n, cand)
    M = build_preconditioner(cfg["precond"], prob.A, prob.coords) if M is None else M
    solver = BlockPCG(prob.A, E, M, work, X0, R0)
    m = cand.size
    R_out = solver.R.copy()  # (n, m)
    # A warm column whose given (true) residual already meets tol needs no iteration.
    finished = np.zeros(m, dtype=bool) if R0 is None else np.linalg.norm(R0, axis=0) <= tol
    capped = 0
    while not finished.all():
        act = np.flatnonzero(~finished)
        solver.step(act, 1)
        ready = act[(solver.recursive_norms(act) <= tol) | solver.done[act]]
        if ready.size:
            _, Rres = solver.true_residual(ready, E[:, ready])
            ok = np.linalg.norm(Rres, axis=0) <= tol
            R_out[:, ready[ok]] = Rres[:, ok]
            finished[ready[ok]] = True
        # A frozen column (rho floor) that still misses tol can never finish: stop it too.
        over = (~finished) & ((solver.iters >= cap) | solver.done)
        capped += int(over.sum())
        R_out[:, over] = solver.R[:, over]
        finished |= over
    return solver.X, R_out, capped, solver.iters, solver.state_bytes


def select_uniform(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Uniform-tolerance PCG from a zero start (see `uniform_solve`)."""
    t0 = time.perf_counter()
    work = WorkCounter()
    X, _, capped, iters, state_bytes = uniform_solve(prob, cfg, work)
    g = point_scores(X, prob.candidates, prob.targets, prob.sigma2)
    return Selection(
        method=cfg["name"],
        chosen=int(prob.candidates[np.argmax(g)]),
        status="converged" if capped == 0 else "cap_partial",
        wall_seconds=time.perf_counter() - t0,
        work=_with_equiv(work, cfg["precond"]["kind"]),
        peak_state_bytes=state_bytes,
        extra={"tol": float(cfg["tol"]), "n_capped": capped, "iters_mean": float(iters.mean())},
    )


def select_fixed_budget(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    t0 = time.perf_counter()
    cand = prob.candidates
    work = WorkCounter()
    M = build_preconditioner(cfg["precond"], prob.A, prob.coords)
    solver = BlockPCG(prob.A, _unit_rhs(prob.n, cand), M, work)
    solver.step(np.arange(cand.size), int(cfg["iters"]))
    g = point_scores(solver.X, cand, prob.targets, prob.sigma2)
    return Selection(
        method=cfg["name"],
        chosen=int(cand[np.argmax(g)]),
        status="budget",
        wall_seconds=time.perf_counter() - t0,
        work=_with_equiv(work, cfg["precond"]["kind"]),
        peak_state_bytes=solver.state_bytes,
        extra={"iters": int(cfg["iters"])},
    )


def _race_columns(
    eligible: np.ndarray, active: np.ndarray, lo: np.ndarray, hi: np.ndarray, width: int
) -> np.ndarray:
    """Columns to advance this round under racing (LUCB-style) allocation.

    Leader b = argmax lower bound over all active columns; challengers = the `width`
    eligible columns other than b with the largest upper bounds. Only these can change
    whether the stop rule l_b > max_{j != b} h_j holds, so the rest wait. If b itself
    cannot move (converged or capped), its slot goes to the next challenger. Intervals
    of waiting columns stay valid (they only shrink by intersection), so certification
    is unaffected; only the order in which work is spent changes.
    """
    idx = np.flatnonzero(eligible)  # (k,)
    if idx.size <= width + 1:
        return idx
    alive = np.flatnonzero(active)
    b = alive[np.argmax(lo[alive])]
    if eligible[b]:
        rest = idx[idx != b]
        return np.concatenate(([b], rest[np.argsort(-hi[rest], kind="stable")[:width]]))
    return idx[np.argsort(-hi[idx], kind="stable")[: width + 1]]


@dataclass
class Elimination:
    """End state of one certified elimination, kept so a later step can recycle it.

    X[:, j] and R[:, j] are column j's iterate and its TRUE residual at that column's last
    check; columns are only stepped right before a check, so (X, R) stay consistent.
    """

    best: int  # column index (into prob.candidates) of the chosen candidate
    status: str
    gap: float
    active: np.ndarray  # (m,) bool
    X: np.ndarray  # (n, m)
    R: np.ndarray  # (n, m)
    iters: np.ndarray  # (m,)
    rounds: int
    lo: np.ndarray  # (m,)
    hi: np.ndarray  # (m,)
    trace: list[dict[str, Any]]
    state_bytes: int
    tighten_matvecs: int = 0  # matvecs spent after certification by `_tighten_topk`
    certificate_info: dict[str, Any] = field(default_factory=dict)


def _tighten_topk(
    cfg: dict[str, Any],
    lo: np.ndarray,
    hi: np.ndarray,
    solver: Any,
    cap: int,
    advance: Callable[[np.ndarray], None],
    work: WorkCounter,
) -> int:
    """Post-certification phase (idea 033): shrink the intervals that set the global bound.

    The online bound of `global_bound.py` adds the k largest upper bounds TopSum_k(h); after
    elimination, retired columns only have "h below the winner", which is loose. Keep stepping
    the columns among the current top-k of h whose relative width (h - l) / l exceeds `rel`,
    until TopSum_k(h) - TopSum_k(l) <= rel * TopSum_k(l). If every top-k column has width
    <= rel * l, the stop rule holds, so the loop ends once those columns are tight. The pick
    is unchanged: intervals only shrink, and the winner's l already exceeds every other h.
    cfg: tighten_topk (k, 0 = off), tighten_rel (default 0.01). Returns matvecs spent.
    """
    k = int(cfg.get("tighten_topk", 0))
    if k <= 0:
        return 0
    rel = float(cfg.get("tighten_rel", 0.01))
    mv0 = work.matvecs
    while True:
        top = np.argsort(-hi, kind="stable")[:k]  # (k,) current top-k of upper bounds
        s_lo = topk_sum(lo, k)
        if hi[top].sum() - s_lo <= rel * s_lo:
            break
        wide = (hi[top] - lo[top]) > rel * lo[top]
        act = top[wide & ~solver.done[top] & (solver.iters[top] < cap)]
        if act.size == 0:  # converged or capped: the bound cannot be tightened further
            break
        advance(act)
    return work.matvecs - mv0


def eliminate(
    prob: GraphGPProblem,
    cfg: dict[str, Any],
    work: WorkCounter,
    X0: np.ndarray | None = None,
    R0: np.ndarray | None = None,
    M: Preconditioner | None = None,
) -> Elimination:
    """Certified elimination. Intervals are intersected across checkpoints.

    Warm start: X0 (n, m) with its exact residual R0 = E - A X0. Intervals are then
    evaluated once before any iteration, so candidates whose warm interval is already
    dominated cost nothing. Cold start (X0 None) is the original method.
    M: prebuilt preconditioner (None: build one on prob.A). The certificate never uses M
    (intervals rest on true residuals of A and lam_floor of A), so any SPD M is safe.

    Allocation (cfg `allocation`, default round_robin):
      round_robin    every active candidate gets `chunk` iterations per round.
      race           after `warmup_chunks` round-robin rounds, only the leader and the
                     `race_width` active candidates with the highest upper bounds are
                     advanced (LUCB-style racing). race_width >= pool size = round_robin.
    Stop rules, checked after every chunk:
      certified      l_b > max_{j != b} h_j          (exact greedy maximizer)
      eps_certified  max_i h_i - l_b <= eps          (score regret <= eps)
      cap            iteration cap reached: return argmax of lower bounds
                     ("cap_unresolved") and record the open interval gap.
    eps = eps_abs + eps_rel * l_b. eps=0 gives the strict rule, which cannot stop on
    an exact tie; that is intended and reported.
    """
    n, cand = prob.n, prob.candidates
    m = cand.size
    chunk, cap = int(cfg["chunk"]), int(cfg["max_iters"])
    eps_abs, eps_rel = float(cfg["eps_abs"]), float(cfg["eps_rel"])
    allocation = cfg.get("allocation", "round_robin")
    if allocation not in ("round_robin", "race"):
        raise ValueError(f"unknown allocation {allocation!r}")
    race_width = int(cfg.get("race_width", 1))
    warmup = int(cfg.get("warmup_chunks", 1))
    if chunk < 1 or cap < 1 or race_width < 1 or warmup < 0:
        raise ValueError("need chunk >= 1, max_iters >= 1, race_width >= 1, warmup_chunks >= 0")
    if (X0 is None) != (R0 is None):
        raise ValueError("a warm start needs both X0 and its exact residual R0")
    E = _unit_rhs(n, cand)
    # bound: residual (||r||/lam radii) | radau (Gauss-Radau energy bound, numerator and
    # denominator) | radau_denominator (ablation: energy bound in the denominator only).
    bound = cfg.get("bound", "residual")
    if bound not in {"residual", "radau", "radau_denominator"}:
        raise ValueError(f"unknown bound: {bound}")
    use_radau = bound != "residual"
    if use_radau and cfg.get("diag_bound", "quadratic") != "quadratic":
        raise ValueError("Gauss-Radau energy bounds need diag_bound=quadratic")
    safety = float(cfg.get("radau_mu_safety", 1.0))
    if not 0.0 < safety <= 1.0:
        raise ValueError("radau_mu_safety must be in (0, 1]; above 1 breaks the certificate")
    # The spectral floor is only needed (and only defined) for the Gauss-Radau modes.
    if use_radau and (cfg.get("fp_safe") or cfg.get("precision", "float64") != "float64"):
        raise ValueError("Gauss-Radau needs float64 residual checks without fp_safe")
    # Drift guard: gamma*rho comes from the CG recurrence, which can drift from the true
    # residual late in the iteration. Columns whose recursive and true residuals differ by
    # more than drift_tol (relative) fall back to the residual bound for that checkpoint.
    drift_tol = float(cfg.get("radau_drift_tol", 1e-3))
    eta = float(cfg.get("radau_eta", 1e-6))
    if eta < 0:
        raise ValueError("radau_eta must be >= 0")
    solver = make_pcg(
        prob.A, E, cfg, work, X0, R0, prob.coords,
        M=M, radau_lam_floor=prob.lam_floor * safety if use_radau else None,
    )  # fmt: skip
    A_diag = prob.A.diagonal()
    R_true = E.copy() if R0 is None else R0.copy()  # (n, m) true residual at last check
    lo, hi = np.zeros(m), np.full(m, np.inf)
    fell_back = np.zeros(m, dtype=bool)  # columns that used the residual fallback at least once
    active = np.ones(m, dtype=bool)
    trace: list[dict[str, Any]] = []
    status = "cap_unresolved"
    rounds = 0
    warm_eval = X0 is not None  # evaluate the warm intervals before stepping
    # The warm evaluation already gives every column a finite interval, which is what the
    # round-robin warmup is for; racing starts right after it.
    race_from = 0 if warm_eval else warmup
    b, gap = 0, np.inf  # overwritten after the first evaluation
    fp_safe = bool(cfg.get("fp_safe", False))
    fp_eta = cfg.get("fp_eta", "cheap")
    fp_info: dict[str, float] = {}
    if fp_safe:
        if cfg.get("diag_bound", "quadratic") != "quadratic":
            raise ValueError("fp_safe supports diag_bound=quadratic only")
        fp_stats = abs_row_stats(prob.A)
        fp_lam = gershgorin_floor(prob.A)  # replaces the exact-model floor tau
        fp_info = {"fp_lam": fp_lam, "fp_lam_model": float(prob.lam_floor)}
        fp_info["fp_max_eta_over_r"] = 0.0

    def advance(act: np.ndarray) -> None:
        """Step columns `act` by one chunk, check their true residuals, shrink intervals."""
        solver.step(act, chunk)
        Xact = solver.iterate(act)  # (n, |act|) float64
        Eact = np.take(E, act, axis=1)
        _, Rres = solver.true_residual(act, Eact, Xact)
        R_true[:, col_index(act)] = Rres
        solver.after_check(act, Rres)  # mixed precision may restart columns here
        refine(act, Xact, Eact, Rres)

    def refine(act: np.ndarray, Xact: np.ndarray, Eact: np.ndarray, Rres: np.ndarray) -> None:
        if fp_safe:
            eta_norm = residual_error_norm(prob.A, Xact, cand[act], fp_eta, fp_stats)  # (|act|,)
            if fp_eta == "exact":  # |A||X| is one extra sparse product per column
                work.matvecs += act.size
                work.check_matvecs += act.size
            l_new, h_new, rhat = score_intervals_fp(
                Xact, Rres, eta_norm, cand[act], prob.targets, A_diag, prob.sigma2, fp_lam
            )  # fmt: skip
            ratio = eta_norm / np.maximum(rhat, 1e-300)
            fp_info["fp_max_eta_over_r"] = max(fp_info["fp_max_eta_over_r"], float(ratio.max()))
        else:
            # x^T A x = x^T (e_i - r): AX = E - R gives q without a second product.
            energy_ub = None
            if use_radau:
                # Correct for drift between the recursive and true residuals. For their
                # difference delta, ||A^{-1} delta||_A <= ||delta|| / sqrt(lam).
                # The relative pad accounts for rounding near convergence.
                true_norm = np.linalg.norm(Rres, axis=0)
                drift = np.linalg.norm(Rres - np.take(solver.R, act, axis=1), axis=0)
                radau = solver.energy_upper(act)  # (|act|,), inf where gamma is unusable
                energy_ub = (1.0 + eta) * (np.sqrt(radau) + drift / np.sqrt(prob.lam_floor)) ** 2
                bad = ~np.isfinite(energy_ub) | (drift > drift_tol * np.maximum(true_norm, 1e-300))
                energy_ub = np.where(bad, np.inf, energy_ub)
                fell_back[act[bad]] = True
            l_new, h_new = score_intervals(
                Xact, Eact - Rres, Rres, cand[act], prob.targets, A_diag,
                prob.sigma2, prob.lam_floor, cfg.get("diag_bound", "quadratic"),
                energy_ub=energy_ub,
                energy_use="denominator" if bound == "radau_denominator" else "both",
            )  # fmt: skip
        lo[act] = np.maximum(lo[act], l_new)
        hi[act] = np.minimum(hi[act], h_new)

    while True:
        if warm_eval:
            act = np.arange(m)
            refine(act, solver.iterate(act), E, R_true)
            warm_eval = False
        else:
            eligible = active & ~solver.done & (solver.iters < cap)
            if allocation == "race" and rounds >= race_from:
                act = _race_columns(eligible, active, lo, hi, race_width)
            else:
                act = np.flatnonzero(eligible)
            if act.size == 0:  # nothing left that can move: cap or exact convergence
                break
            advance(act)
            rounds += 1

        alive = np.flatnonzero(active)
        b = alive[np.argmax(lo[alive])]
        lb = lo[b]
        active &= hi >= lb  # retire candidates whose upper bound is below the best lower
        others = np.flatnonzero(active)
        others = others[others != b]
        max_hi_other = hi[others].max() if others.size else -np.inf
        gap = max(hi[active].max() - lb, 0.0)
        if cfg.get("trace", False):
            trace.append({
                "iters": int(solver.iters[b]), "n_active": int(active.sum()),
                "matvecs": work.matvecs, "best": int(cand[b]), "lo_best": float(lb),
                "hi_best": float(hi[b]), "max_hi_other": float(max_hi_other),
            })  # fmt: skip
        if lb > max_hi_other:
            status = "certified"
            break
        if gap <= eps_abs + eps_rel * lb:
            status = "eps_certified"
            break
    tighten_mv = 0
    if status != "cap_unresolved":  # an unresolved pick has nothing to certify globally
        tighten_mv = _tighten_topk(cfg, lo, hi, solver, cap, advance, work)
    return Elimination(
        int(b), status, float(gap), active, solver.full_iterate(), R_true, solver.iters, rounds,
        lo, hi, trace, solver.state_bytes + (R_true.nbytes if X0 is not None else 0), tighten_mv,
        {**fp_info, "bound": bound, "radau_mu": solver.radau_mu if use_radau else None,
         "radau_fallbacks": int(fell_back.sum())},
    )  # fmt: skip


def adaptive_selection(
    prob: GraphGPProblem,
    cfg: dict[str, Any],
    el: Elimination,
    work: WorkCounter,
    t0: float,
    extra: dict[str, Any] | None = None,
) -> Selection:
    """Package an elimination result as a Selection record."""
    return Selection(
        method=cfg["name"],
        chosen=int(prob.candidates[el.best]),
        status=el.status,
        wall_seconds=time.perf_counter() - t0,
        work=_with_equiv(work, cfg["precond"]["kind"]),
        peak_state_bytes=el.state_bytes,
        extra={
            "final_gap": el.gap,
            "n_active_final": int(el.active.sum()),
            "iters_max": int(el.iters.max()),
            "iters_mean": float(el.iters.mean()),
            "rounds": el.rounds,
            "tighten_matvecs": el.tighten_matvecs,
            **el.certificate_info,
            "trace": el.trace,
            # Final certified intervals, only on request (tests, diagnostics): (m,) each.
            **({"lo": el.lo.copy(), "hi": el.hi.copy()} if cfg.get("keep_intervals") else {}),
            **(extra or {}),
        },
    )


def select_adaptive(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Certified elimination from a zero start (see `eliminate`)."""
    t0 = time.perf_counter()
    work = WorkCounter()
    return adaptive_selection(prob, cfg, eliminate(prob, cfg, work), work, t0)


def select_direct_method(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Direct solve listed as a method, e.g. to compare fill-reducing orderings."""
    return select_direct(prob, cfg)[0]


SELECTORS = {
    "direct": select_direct_method,
    "uniform_pcg": select_uniform,
    "fixed_budget": select_fixed_budget,
    "adaptive": select_adaptive,
}
