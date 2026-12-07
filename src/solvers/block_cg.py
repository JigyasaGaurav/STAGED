"""Coupled block PCG (shared block Krylov space) vs independent PCG columns (idea 057, queue 135).

`BlockPCG` (pcg.py) batches independent CG runs: column j only ever searches its own Krylov space
K_m(M^-1 A, M^-1 r_j). Coupled block CG (O'Leary, Lin. Alg. Appl. 29, 1980) searches the sum of all
columns' spaces with matrix-valued coefficients, so every column profits from the directions the
others found; its convergence is governed by lambda_{s+1}/lambda_n instead of lambda_1/lambda_n
(s = block width), i.e. it deflates the s smallest modes of M^-1 A.

Implemented in the breakdown-free form (Ji & Li, BIT 57, 2017): the search block is
re-orthonormalized each iteration by a rank-revealing QR, and directions that became linearly
dependent are dropped,
so the s x s systems never become singular. Columns whose residual met the tolerance leave the
active right-hand-side set (their iterate is final); the Galerkin condition holds per column, so the
remaining columns keep their optimality over the accumulated search space.

    R = B - A X, Z = M^-1 R, P = orth(Z)
    loop:  Q = A P,  G = P'Q  (SPD),  alpha = G^-1 P'R,  X += P alpha,  R -= Q alpha
           Z = M^-1 R_active,  beta = -G^-1 Q'Z,  P = orth(Z + P beta)

Work: one sparse product per column of P (= current rank), one preconditioner apply per active
column; the dense block algebra (QR, P'Q, small solves) costs O(n s^2) and is timed in wall.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import Preconditioner


def orth(Y: np.ndarray, drop_tol: float) -> np.ndarray:
    """Orthonormal basis of range(Y) by pivoted QR.

    Drops directions with |R_ii| <= drop_tol |R_00|. (n, s) -> (n, r), r <= s.
    Returns an (n, 0) array if Y is (numerically) zero.
    """
    if Y.shape[1] == 0:
        return Y
    Q, Rf, _ = sla.qr(Y, mode="economic", pivoting=True)  # (n, s), (s, s)
    d = np.abs(np.diag(Rf))
    if d.size == 0 or d[0] == 0.0:
        return Y[:, :0]
    r = int(np.sum(d > drop_tol * d[0]))
    return np.ascontiguousarray(Q[:, :r])


def coupled_block_pcg(
    A: sp.csr_matrix,
    B: np.ndarray,
    M: Preconditioner,
    work: WorkCounter,
    rtol: float,
    max_iters: int,
    drop_tol: float = 1e-10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve A X = B (n, b) from X = 0 until ||r_j|| <= rtol ||b_j|| for every column j.

    Returns X and info: iterations, rank per iteration, per-column iteration of convergence,
    final true relative residuals (counted as check work).
    """
    n, b = B.shape
    X = np.zeros((n, b))  # (n, b)
    R = B.copy()  # (n, b) recursive residual
    bnorm = np.linalg.norm(B, axis=0)  # (b,)
    active = np.flatnonzero(bnorm > 0.0)
    conv_iter = np.zeros(b, dtype=int)
    Z = M.apply(R[:, active])  # (n, |active|)
    work.precond_applies += active.size
    P = orth(Z, drop_tol)  # (n, r)
    ranks: list[int] = []
    it = 0
    while active.size and it < max_iters and P.shape[1]:
        it += 1
        Q = A @ P  # (n, n) x (n, r) -> (n, r)
        work.matvecs += P.shape[1]
        ranks.append(P.shape[1])
        G = P.T @ Q  # (r, r), SPD
        cf = sla.cho_factor(G)
        alpha = sla.cho_solve(cf, P.T @ R[:, active])  # (r, |active|)
        X[:, active] += P @ alpha
        R[:, active] -= Q @ alpha
        done = np.linalg.norm(R[:, active], axis=0) <= rtol * bnorm[active]
        conv_iter[active[done]] = it
        active = active[~done]
        if not active.size:
            break
        Z = M.apply(R[:, active])  # (n, |active|)
        work.precond_applies += active.size
        beta = -sla.cho_solve(cf, Q.T @ Z)  # (r, |active|)
        P = orth(Z + P @ beta, drop_tol)  # (n, r')
    conv_iter[active] = -1  # not converged within max_iters
    AX = A @ X  # true residual check
    work.matvecs += b
    work.check_matvecs += b
    true_rel = np.linalg.norm(B - AX, axis=0) / np.where(bnorm > 0, bnorm, 1.0)
    return X, {"iterations": it, "ranks": ranks, "conv_iter": conv_iter, "true_rel": true_rel}


def independent_pcg(
    A: sp.csr_matrix,
    B: np.ndarray,
    M: Preconditioner,
    work: WorkCounter,
    rtol: float,
    max_iters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Baseline: the project's batched independent PCG (BlockPCG), same stopping rule per column."""
    b = B.shape[1]
    bnorm = np.linalg.norm(B, axis=0)
    solver = BlockPCG(A, B, M, work)
    active = np.flatnonzero(bnorm > 0.0)
    conv_iter = np.zeros(b, dtype=int)
    it = 0
    while active.size and it < max_iters:
        it += 1
        solver.step(active)
        done = solver.recursive_norms(active) <= rtol * bnorm[active]
        conv_iter[active[done]] = it
        active = active[~done]
    conv_iter[active] = -1
    X = solver.full_iterate()
    AX = A @ X
    work.matvecs += b
    work.check_matvecs += b
    true_rel = np.linalg.norm(B - AX, axis=0) / np.where(bnorm > 0, bnorm, 1.0)
    return X, {"iterations": it, "conv_iter": conv_iter, "true_rel": true_rel}
