"""Local patch solves as a certified warm start for the elimination (queue 45, idea 024).

For candidate i let B = the graph ball of radius rho around i (hop distance in the
sparsity graph of A). Solve the small system A_BB y = e_i|_B and extend y by zero:
x = [y; 0]. Its TRUE global residual is
    r = e_i - A x = [0 on B; -A_{B'B} y on the outer layer B' = N(B) minus B],
so it is supported on one layer of nodes and the usual interval of bounds.py applies
unchanged (it needs only x, A x and r). Why this can beat global PCG at equal radius:
k steps of (Jacobi-)PCG from zero give an iterate in span{e_j : j in ball_k(i)}, and x is
the A-norm-best vector in that span (Galerkin projection), so ||s_i - x||_A is no larger
than after k PCG steps, while the patch costs a local factorization instead of k global
block products. Survivors then continue with certified PCG from x (warm start).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.acquisition.bounds import score_intervals
from src.acquisition.selectors import Selection, _unit_rhs, adaptive_selection, eliminate
from src.gp.model import GraphGPProblem
from src.solvers.pcg import WorkCounter


def graph_balls(A: sp.csr_matrix, cand: np.ndarray, radius: int) -> sp.csc_matrix:
    """Indicator of the hop-distance balls: column j marks ball_radius(cand[j]). (n, m)."""
    n, m = A.shape[0], cand.size
    P = A.copy().tocsr()
    P.data = np.ones_like(P.data)  # sparsity pattern only; A has a nonzero diagonal
    M = sp.csc_matrix((np.ones(m), (cand, np.arange(m))), shape=(n, m))
    for _ in range(radius):
        M = (P @ M).tocsc()  # (n, n) @ (n, m) -> (n, m): grow every ball by one hop
        M.data = np.ones_like(M.data)
    return M


def patch_warm_start(
    A: sp.csr_matrix, cand: np.ndarray, radius: int
) -> tuple[np.ndarray, dict[str, float]]:
    """Patch iterates X0 (n, m), each the exact solve on its ball, zero outside."""
    n, m = A.shape[0], cand.size
    balls = graph_balls(A, cand, radius)
    X0 = np.zeros((n, m))
    sizes = np.empty(m)
    fill = 0
    for j in range(m):
        B = balls.indices[balls.indptr[j] : balls.indptr[j + 1]]  # sorted node ids
        sizes[j] = B.size
        A_BB = A[B][:, B].tocsc()  # (|B|, |B|) SPD principal submatrix
        rhs = (B == cand[j]).astype(float)  # e_i restricted to B
        lu = splu(A_BB, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        fill += lu.L.nnz + lu.U.nnz
        X0[B, j] = lu.solve(rhs)
    stats = {"ball_size_mean": float(sizes.mean()), "ball_size_max": float(sizes.max()),
             "patch_fill": float(fill)}  # fmt: skip
    return X0, stats


def select_patch_adaptive(prob: GraphGPProblem, cfg: dict[str, Any]) -> Selection:
    """Certified elimination warm-started from local patch solves (radius cfg `patch_radius`)."""
    t0 = time.perf_counter()
    work = WorkCounter()
    cand = prob.candidates
    m = cand.size
    X0, stats = patch_warm_start(prob.A, cand, int(cfg["patch_radius"]))
    t_patch = time.perf_counter() - t0
    E = _unit_rhs(prob.n, cand)  # (n, m)
    R0 = E - prob.A @ X0  # true residual, computed globally: counted as one check per column
    work.matvecs += m
    work.check_matvecs += m
    # Diagnostic only: how much the warm intervals alone retire (eliminate repeats this eval).
    lo, hi = score_intervals(
        X0, E - R0, R0, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
        cfg.get("diag_bound", "quadratic"),
    )  # fmt: skip
    retired0 = float(np.mean(hi < lo.max()))
    el = eliminate(prob, cfg, work, X0, R0)
    extra = {
        "patch_radius": int(cfg["patch_radius"]),
        "patch_seconds": t_patch,
        "warm_retired_frac": retired0,
        "warm_rnorm_median": float(np.median(np.linalg.norm(R0, axis=0))),
        **stats,
    }
    return adaptive_selection(prob, cfg, el, work, t0, extra)
