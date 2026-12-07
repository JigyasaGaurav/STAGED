"""Selected inversion and shifted-diagonal score bounds (069, Codex 12-07c idea 2).

Fixed-order LDL': SciPy's SuperLU with natural column order, no equilibration and diagonal
pivoting (diag_pivot_thresh 0) on an SPD matrix gives A = L U with U = D L' (no pivoting is
needed for SPD); the factor is verified, not assumed. The caller applies the fill-reducing
symmetric permutation (METIS ND) beforehand.

Takahashi recurrence (Takahashi, Fagan, Chin 1973; Lin et al. "SelInv", ACM TOMS 2011): with
K_j = {k > j : L_kj != 0}, processing columns j = n-1, ..., 0,
    C_{K j} = -C_{K K} L_{K j},     C_jj = 1/D_j - L_{K j}' C_{K j},
and every entry of C_{K K} lies on the filled pattern (K_j is a clique of the filled graph).
Pilot storage: C is kept in a dense (n, n) array and only filled-pattern entries are written
and read; work is sum_j |K_j|^2, the selected-inversion cost. A production version would store C
on the factor pattern; the dense array only makes the gathers cheaper, so measured times are
optimistic for this Python recurrence.

Shifted-diagonal bound (all-target scores need q_i = (A^{-2})_ii): for 0 < h < lam0 <= lam_min(A),
    Q_i(h) = [(A - hI)^{-1} - (A + hI)^{-1}]_ii / (2h) = [(A^2 - h^2 I)^{-1}]_ii,
and per eigenvalue lam >= lam0: 1/lam^2 <= 1/(lam^2 - h^2) <= 1/(lam^2 (1 - h^2/lam0^2)), so
    (1 - h^2/lam0^2) Q_i(h) <= q_i <= Q_i(h).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def ldl_natural(A: sp.spmatrix, check_tol: float = 1e-10) -> tuple[sp.csc_matrix, np.ndarray]:
    """(L unit lower (n, n) csc, D (n,)) with A = L diag(D) L' in the given order."""
    lu = splu(sp.csc_matrix(A), permc_spec="NATURAL", diag_pivot_thresh=0.0,
              options={"Equil": False, "SymmetricMode": True})  # fmt: skip
    n = A.shape[0]
    if not (np.array_equal(lu.perm_r, np.arange(n)) and np.array_equal(lu.perm_c, np.arange(n))):
        raise RuntimeError("SuperLU permuted rows/columns; not a fixed-order LDL'")
    L, U = lu.L.tocsc(), lu.U.tocsc()
    D = U.diagonal()  # (n,)
    err = abs(U - sp.diags(D) @ L.T).max()
    if err > check_tol * np.abs(D).max():
        raise RuntimeError(f"U != D L' (max err {err:.2e})")
    L.sort_indices()
    return L, D


def selected_inverse_diag(L: sp.csc_matrix, D: np.ndarray) -> np.ndarray:
    """diag(A^{-1}) (n,) by the Takahashi recurrence on the filled pattern of L."""
    n = D.size
    C = np.zeros((n, n))  # pilot storage, see module doc; only filled-pattern entries are used
    ip, ix, dx = L.indptr, L.indices, L.data
    for j in range(n - 1, -1, -1):
        lo, hi = ip[j], ip[j + 1]
        rows, vals = ix[lo:hi], dx[lo:hi]
        keep = rows > j
        K, lK = rows[keep], vals[keep]  # (|K|,)
        if K.size:
            cK = -C[np.ix_(K, K)] @ lK  # (|K|,)
            C[K, j] = cK
            C[j, K] = cK
            C[j, j] = 1.0 / D[j] - lK @ cK
        else:
            C[j, j] = 1.0 / D[j]
    return np.diag(C).copy()


def selinv_flops(L: sp.csc_matrix) -> int:
    """sum_j |K_j|^2: multiply-adds of the recurrence."""
    nnz_below = np.diff(L.indptr) - 1  # unit diagonal stored in each column
    return int(np.sum(nnz_below.astype(np.int64) ** 2))


def carry_delta(
    v_c: np.ndarray, u_c: np.ndarray, d_j: float, gamma: float, sigma2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact changes of d_i = C_ii and q_i = (C W C)_ii after observing j (queue 164).

    C+ = C - beta v v', v = C e_j, beta = 1 / (sigma2 + C_jj), so with u = C W v, gamma = v'W v:
        d_i+ = d_i - beta v_i^2,   q_i+ = q_i - 2 beta v_i u_i + beta^2 gamma v_i^2.
    Both are known additive terms, so an interval [lo_i, hi_i] on q_i shifts exactly.
    v_c, u_c: v and u at the candidates (m,) -> (delta_d (m,), delta_q (m,)).
    """
    beta = 1.0 / (sigma2 + d_j)
    return -beta * v_c**2, -2.0 * beta * v_c * u_c + beta**2 * gamma * v_c**2


def shifted_q_bounds(
    diag_minus: np.ndarray, diag_plus: np.ndarray, h: float, lam0: float
) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) on q_i = (A^{-2})_ii from diag((A -+ hI)^{-1}); needs 0 < h < lam0."""
    if not 0 < h < lam0:
        raise ValueError("need 0 < h < lam0 <= lambda_min(A)")
    Q = (diag_minus - diag_plus) / (2.0 * h)
    return (1.0 - h**2 / lam0**2) * Q, Q
