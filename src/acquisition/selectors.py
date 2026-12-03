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
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.acquisition.bounds import exact_scores, point_scores, score_intervals
from src.gp.model import GraphGPProblem
from src.solvers.direct import factorize
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import build_preconditioner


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
PRECOND_MATVEC_COST = {"none": 0.0, "jacobi": 0.0, "ssor": 1.0}


def _with_equiv(work: WorkCounter, precond_kind: str) -> dict[str, float]:
    d: dict[str, float] = dict(work.as_dict())
    d["work_equiv"] = work.matvecs + PRECOND_MATVEC_COST[precond_kind] * work.precond_applies
    return d


def _unit_rhs(n: int, cand: np.ndarray) -> np.ndarray:
    E = np.zeros((n, cand.size))  # (n, m)
    E[cand, np.arange(cand.size)] = 1.0
    return E


def select_direct(prob: GraphGPProblem, cfg: dict[str, Any]) -> tuple[Selection, np.ndarray]:
    """Exact reference. Also returns the exact score vector over prob.candidates."""
    t0 = time.perf_counter()
    fac = factorize(prob.A, cfg["ordering"])
    S = fac.solve_columns(prob.n, prob.candidates, int(cfg["batch"]))  # (n, m)
    g = exact_scores(S, prob.candidates, prob.targets, prob.sigma2)
    wall = time.perf_counter() - t0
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
            "solves": int(prob.candidates.size),
        },
    )
    return sel, g


def select_uniform(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Run each column until the recursive AND true residual norms are <= tol."""
    t0 = time.perf_counter()
    n, cand = prob.n, prob.candidates
    tol, cap = float(cfg["tol"]), int(cfg["max_iters"])
    work = WorkCounter()
    E = _unit_rhs(n, cand)
    solver = BlockPCG(prob.A, E, build_preconditioner(cfg["precond"], prob.A), work)
    m = cand.size
    finished = np.zeros(m, dtype=bool)
    capped = 0
    while not finished.all():
        act = np.flatnonzero(~finished)
        solver.step(act, 1)
        ready = act[(solver.recursive_norms(act) <= tol) | solver.done[act]]
        if ready.size:
            _, Rres = solver.true_residual(ready, E[:, ready])
            finished[ready[np.linalg.norm(Rres, axis=0) <= tol]] = True
        over = (~finished) & (solver.iters >= cap)
        capped += int(over.sum())
        finished |= over
    g = point_scores(solver.X, cand, prob.targets, prob.sigma2)
    return Selection(
        method=cfg["name"],
        chosen=int(cand[np.argmax(g)]),
        status="converged" if capped == 0 else "cap_partial",
        wall_seconds=time.perf_counter() - t0,
        work=_with_equiv(work, cfg["precond"]["kind"]),
        peak_state_bytes=solver.state_bytes,
        extra={"tol": tol, "n_capped": capped, "iters_mean": float(solver.iters.mean())},
    )


def select_fixed_budget(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    t0 = time.perf_counter()
    cand = prob.candidates
    work = WorkCounter()
    solver = BlockPCG(
        prob.A, _unit_rhs(prob.n, cand), build_preconditioner(cfg["precond"], prob.A), work
    )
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


def select_adaptive(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Certified elimination. Intervals are intersected across checkpoints.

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
    t0 = time.perf_counter()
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
    work = WorkCounter()
    E = _unit_rhs(n, cand)
    solver = BlockPCG(prob.A, E, build_preconditioner(cfg["precond"], prob.A), work)
    A_diag = prob.A.diagonal()
    lo, hi = np.zeros(m), np.full(m, np.inf)
    active = np.ones(m, dtype=bool)
    trace: list[dict[str, Any]] = []
    status = "cap_unresolved"
    rounds = 0
    b, gap = 0, np.inf  # overwritten after the first round (round 0 always steps)
    while True:
        eligible = active & ~solver.done & (solver.iters < cap)
        if allocation == "race" and rounds >= warmup:
            act = _race_columns(eligible, active, lo, hi, race_width)
        else:
            act = np.flatnonzero(eligible)
        if act.size == 0:  # nothing left that can move: cap or exact convergence
            break
        solver.step(act, chunk)
        rounds += 1
        AX, Rres = solver.true_residual(act, E[:, act])
        l_new, h_new = score_intervals(
            solver.X[:, act], AX, Rres, cand[act], prob.targets, A_diag,
            prob.sigma2, prob.lam_floor, cfg.get("diag_bound", "quadratic"),
        )  # fmt: skip
        lo[act] = np.maximum(lo[act], l_new)
        hi[act] = np.minimum(hi[act], h_new)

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

    return Selection(
        method=cfg["name"],
        chosen=int(cand[b]),
        status=status,
        wall_seconds=time.perf_counter() - t0,
        work=_with_equiv(work, cfg["precond"]["kind"]),
        peak_state_bytes=solver.state_bytes,
        extra={
            "final_gap": float(gap),
            "n_active_final": int(active.sum()),
            "iters_max": int(solver.iters.max()),
            "iters_mean": float(solver.iters.mean()),
            "rounds": rounds,
            "trace": trace,
            # Final certified intervals, only on request (tests, diagnostics): (m,) each.
            **({"lo": lo.copy(), "hi": hi.copy()} if cfg.get("keep_intervals", False) else {}),
        },
    )


def select_direct_method(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Direct solve listed as a method, e.g. to compare fill-reducing orderings."""
    return select_direct(prob, cfg)[0]


SELECTORS = {
    "direct": select_direct_method,
    "uniform_pcg": select_uniform,
    "fixed_budget": select_fixed_budget,
    "adaptive": select_adaptive,
}
