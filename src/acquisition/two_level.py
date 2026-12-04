"""Two-level patch warm start (queue 58, idea 028): local patch solves plus a coarse correction.

026 found that on refined grids the error of a one-level patch iterate is a smooth, global
field (the exact error norm d* is flat in the patch radius), which no local solve can remove.
A Galerkin coarse correction does: with a coarse basis P (n, n_c) and A_c = P^T A P,
    x <- x + P A_c^{-1} P^T (e_i - A x)
makes the error A-orthogonal to range(P), i.e. removes its best A-norm approximation in the
coarse space. Steps are composed as in multiplicative Schwarz; `order` is a string over
{c, l}: "lc" = local patch then coarse, "clc" = coarse, local, coarse (symmetric sweep).
Every step is a Galerkin projection, so the A-norm error never grows.

Certification is unchanged: the final iterate X0 is certified through its TRUE residual
R0 = E - A X0 (global now, not one layer), exactly as in 024.

Coarse bases (`coarse.kind`):
  sa        smoothed-aggregation prolongator from pyamg, composed over `levels` levels
            (`smooth: false` uses the tentative piecewise-constant aggregates instead);
  identity  P = I, so one coarse step returns the exact column (known-answer test).

Work: every global residual is m matvecs. A coarse step on m columns costs
P^T R, the coarse triangular solves and P Y, i.e. 2 nnz(P) + nnz(L_c) + nnz(U_c)
multiply-adds per column, converted to fine matvec equivalents by dividing by nnz(A).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.acquisition.bounds import score_intervals
from src.acquisition.patch import patch_warm_start
from src.acquisition.selectors import Selection, _unit_rhs, adaptive_selection, eliminate
from src.gp.model import GraphGPProblem
from src.solvers.pcg import WorkCounter


class CoarseSpace:
    """Galerkin coarse correction P A_c^{-1} P^T with a sparse LU of A_c = P^T A P."""

    def __init__(self, A: sp.csr_matrix, cfg: dict[str, Any]) -> None:
        self.P = coarse_basis(A, cfg)  # (n, n_c)
        Ac = (self.P.T @ A @ self.P).tocsc()  # (n_c, n_c) SPD
        self.lu = splu(Ac, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        self.n_coarse = int(Ac.shape[0])
        fill = self.lu.L.nnz + self.lu.U.nnz
        # Per-column cost of one correction in fine matvec equivalents (see module docstring).
        self.equiv_per_col = (2 * self.P.nnz + fill) / A.nnz
        self.stats = {
            "n_coarse": float(self.n_coarse),
            "coarse_nnz_P": float(self.P.nnz),
            "coarse_fill": float(fill),
            "coarse_equiv_per_col": float(self.equiv_per_col),
        }

    def correct(self, R: np.ndarray) -> np.ndarray:
        """(n, m) residuals -> (n, m) corrections P A_c^{-1} P^T R."""
        Y = self.lu.solve(np.asarray(self.P.T @ R))  # (n_c, m)
        return np.asarray(self.P @ Y)  # (n, m)


def coarse_basis(A: sp.csr_matrix, cfg: dict[str, Any]) -> sp.csr_matrix:
    """Coarse basis P (n, n_c) from cfg {kind, levels, smooth}."""
    kind = cfg["kind"]
    if kind == "identity":
        return sp.identity(A.shape[0], format="csr")
    if kind == "sa":
        import pyamg

        levels = int(cfg.get("levels", 1))
        ml = pyamg.smoothed_aggregation_solver(
            A.tocsr(), symmetry="symmetric", max_levels=levels + 1, max_coarse=1, keep=True
        )  # keep=True stores the tentative prolongators T next to the smoothed P
        attr = "P" if bool(cfg.get("smooth", True)) else "T"
        P = getattr(ml.levels[0], attr).tocsr()
        for lev in ml.levels[1:levels]:
            P = (P @ getattr(lev, attr)).tocsr()  # compose prolongators down to level `levels`
        return P
    raise ValueError(f"unknown coarse space: {kind}")


def two_level_warm_start(
    A: sp.csr_matrix, cand: np.ndarray, cfg: dict[str, Any], work: WorkCounter | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Two-level iterates X0 and their true residuals R0 = E - A X0, both (n, m)."""
    n, m = A.shape[0], cand.size
    order = str(cfg.get("order", "lc"))
    radius = int(cfg["patch_radius"])
    t0 = time.perf_counter()
    cs = CoarseSpace(A, cfg["coarse"])
    stats: dict[str, float] = {"coarse_setup_seconds": time.perf_counter() - t0, **cs.stats}
    E = _unit_rhs(n, cand)  # (n, m)
    X = np.zeros((n, m))
    R = E.copy()  # residual of X = 0
    coarse_equiv = 0.0
    for k, step in enumerate(order):
        if step == "c":
            X += cs.correct(R)
            coarse_equiv += cs.equiv_per_col * m
        elif step == "l":
            dX, pstats = patch_warm_start(A, cand, radius, rhs=R)
            X += dX
            stats.update(pstats)
        else:
            raise ValueError(f"unknown two-level step {step!r} in order {order!r}")
        R = E - A @ X  # (n, m) true residual after this step
        if work is not None and k < len(order) - 1:
            work.matvecs += m  # intermediate residuals; the final one is counted by the caller
    if work is not None:
        # Coarse work in fine matvec equivalents, rounded up so it is never under-counted.
        work.matvecs += math.ceil(coarse_equiv)
    stats["coarse_matvec_equiv"] = coarse_equiv
    return X, R, stats


def select_two_level_patch(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Certified elimination warm-started from two-level patch iterates."""
    t0 = time.perf_counter()
    work = WorkCounter()
    cand = prob.candidates
    m = cand.size
    X0, R0, stats = two_level_warm_start(prob.A, cand, cfg, work)
    t_warm = time.perf_counter() - t0
    work.matvecs += m  # final true residual R0
    work.check_matvecs += m
    E = _unit_rhs(prob.n, cand)  # (n, m)
    lo, hi = score_intervals(
        X0, E - R0, R0, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
        cfg.get("diag_bound", "quadratic"),
    )  # fmt: skip
    retired0 = float(np.mean(hi < lo.max()))
    el = eliminate(prob, cfg, work, X0, R0)
    extra = {
        "patch_radius": int(cfg["patch_radius"]),
        "order": str(cfg.get("order", "lc")),
        "patch_seconds": t_warm,
        "warm_retired_frac": retired0,
        "warm_rnorm_median": float(np.median(np.linalg.norm(R0, axis=0))),
        **stats,
    }
    return adaptive_selection(prob, cfg, el, work, t0, extra)
