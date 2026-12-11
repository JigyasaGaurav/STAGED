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

    def solve_columns(self, n: int, cols: np.ndarray, batch: int) -> np.ndarray:
        """Return A^{-1}[:, cols] (n, |cols|), solving in batches of unit vectors."""
        out = np.empty((n, cols.size))
        for s in range(0, cols.size, batch):
            c = cols[s : s + batch]
            E = np.zeros((n, c.size))
            E[c, np.arange(c.size)] = 1.0
            out[:, s : s + c.size] = self.lu.solve(E)  # type: ignore[attr-defined]
        return out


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
    return DirectFactor(lu, ordering, int(lu.L.nnz + lu.U.nnz), setup)
