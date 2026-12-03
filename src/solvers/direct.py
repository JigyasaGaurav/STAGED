"""Sparse direct baseline: one factorization reused for many right-hand sides.

CHOLMOD (scikit-sparse) is not installable on this system, so the factor is scipy's
SuperLU. It is reported as sparse LU everywhere; LU fill on an SPD matrix overstates
what a Cholesky factor would need.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


@dataclass
class DirectFactor:
    lu: object
    ordering: str
    factor_nnz: int
    setup_seconds: float
    factor_flops: float
    solve_flops_per_rhs: float

    def solve_columns(self, n: int, cols: np.ndarray, batch: int) -> np.ndarray:
        """Return A^{-1}[:, cols] (n, |cols|), solving in batches of unit vectors."""
        out = np.empty((n, cols.size))
        for s in range(0, cols.size, batch):
            c = cols[s : s + batch]
            E = np.zeros((n, c.size))
            E[c, np.arange(c.size)] = 1.0
            out[:, s : s + c.size] = self.lu.solve(E)  # type: ignore[attr-defined]
        return out


def lu_flop_counts(L: sp.spmatrix, U: sp.spmatrix) -> tuple[float, float]:
    """Flops of the right-looking elimination that produced L U, and of one dense-RHS solve.

    Pivot k scales its l_k sub-diagonal entries of L (l_k divisions) and applies a rank-1
    update to the l_k x u_k block (l_k * u_k multiply-adds = 2 l_k u_k flops), where l_k
    and u_k are the off-diagonal nonzero counts of column k of L and row k of U. Counting
    only structural nonzeros of the computed factors gives the exact multiply-add count of
    the sparse elimination (zeros in the factor pattern cost nothing). SuperLU's L has a
    unit diagonal it stores explicitly. A solve with a dense right-hand side does one
    multiply-add per off-diagonal factor entry plus n divisions by diag(U).
    """
    n = L.shape[0]
    Lc = sp.csc_matrix(L)
    Ur = sp.csr_matrix(U)
    l_k = np.diff(Lc.indptr) - (Lc.diagonal() != 0)  # (n,) strictly-lower count per column
    u_k = np.diff(Ur.indptr) - (Ur.diagonal() != 0)  # (n,) strictly-upper count per row
    factor = float(np.sum(l_k) + 2.0 * np.sum(l_k.astype(np.float64) * u_k))
    solve = float(2.0 * (l_k.sum() + u_k.sum()) + n)
    return factor, solve


def factorize(A: sp.csr_matrix, ordering: str) -> DirectFactor:
    """Factor A with SuperLU. ordering in {NATURAL, MMD_AT_PLUS_A, COLAMD, MMD_ATA}.

    For SPD A, symmetric_mode with an A + A^T ordering keeps pivots on the diagonal,
    which is the closest SuperLU gets to a Cholesky-style elimination.
    """
    t0 = time.perf_counter()
    lu = splu(
        A.tocsc(),
        permc_spec=ordering,
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    setup = time.perf_counter() - t0
    f_flops, s_flops = lu_flop_counts(lu.L, lu.U)
    return DirectFactor(lu, ordering, int(lu.L.nnz + lu.U.nnz), setup, f_flops, s_flops)
