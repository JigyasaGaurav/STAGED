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
    chol_factor_flops: float = float("nan")
    chol_solve_flops_per_rhs: float = float("nan")
    chol_nnz: int = 0
    perm: np.ndarray | None = None  # elimination order if A was permuted before SuperLU
    count_seconds: float = 0.0  # time spent counting flops (copies L, U); callers exclude it
    sep_by_depth: list[int] | None = None  # ND_SPECTRAL only: total separator nodes per depth

    def solve_columns(self, n: int, cols: np.ndarray, batch: int) -> np.ndarray:
        """Return A^{-1}[:, cols] (n, |cols|), solving in batches of unit vectors."""
        out = np.empty((n, cols.size))
        for s in range(0, cols.size, batch):
            c = cols[s : s + batch]
            E = np.zeros((n, c.size))
            E[c, np.arange(c.size)] = 1.0
            out[:, s : s + c.size] = self.solve(E)
        return out

    def solve(self, B: np.ndarray) -> np.ndarray:
        """Return A^{-1} B for a dense (n, k) right-hand side."""
        if self.perm is None:
            return self.lu.solve(B)  # type: ignore[attr-defined]
        out = np.empty_like(B)
        out[self.perm] = self.lu.solve(B[self.perm])  # (P A P^T)(P x) = P b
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


def cholesky_flop_counts(L: sp.spmatrix) -> tuple[float, float, int]:
    """Cholesky flops, per-RHS solve flops and nnz(L) for the pattern of SuperLU's L.

    With diagonal pivoting on SPD A (SymmetricMode, diag_pivot_thresh 0) the strictly lower
    pattern of L is the Cholesky pattern. Column k with c_k off-diagonal entries costs one
    sqrt, c_k divisions and c_k (c_k + 1) / 2 multiply-adds for the lower triangle of its
    rank-1 update: n + sum(c_k^2 + 2 c_k) flops. A solve is two triangular sweeps,
    2 (2 sum c_k + n) flops.
    """
    Lc = sp.csc_matrix(L)
    c = (np.diff(Lc.indptr) - (Lc.diagonal() != 0)).astype(np.float64)  # (n,)
    n = Lc.shape[0]
    return float(n + np.sum(c * c + 2.0 * c)), float(4.0 * c.sum() + 2.0 * n), int(c.sum() + n)


def factorize(
    A: sp.csr_matrix,
    ordering: str,
    coords: np.ndarray | None = None,
    nd_leaf: int = 2,
    nd_spectral: dict | None = None,
    nd_metis: dict | None = None,
) -> DirectFactor:
    """Factor A with SuperLU. ordering in {NATURAL, MMD_AT_PLUS_A, COLAMD, MMD_ATA, ND_GRID,
    ND_TORUS, ND_SPECTRAL, ND_METIS}.

    ND_METIS orders by METIS multilevel nested dissection of the graph of A (no coordinates;
    nd_metis = keyword options of metis_nested_dissection: seed, nseps, niter, ccorder).

    For SPD A, symmetric_mode with an A + A^T ordering keeps pivots on the diagonal,
    which is the closest SuperLU gets to a Cholesky-style elimination. ND_GRID (grids only,
    needs coords) permutes A by geometric nested dissection and factors with NATURAL order;
    the ordering time is included in setup_seconds. ND_TORUS is the same with periodic-aware
    separators (two planes per wrapping axis), for torus graphs. ND_SPECTRAL orders by recursive
    Fiedler bisection of the graph of A (no coordinates; nd_leaf = leaf size; nd_spectral =
    extra keyword options of spectral_nested_dissection: dense_max, n_candidates, eig_solver).
    """
    t0 = time.perf_counter()
    perm, sep_by_depth = None, None
    if ordering in ("ND_GRID", "ND_TORUS"):
        from src.solvers.ordering import grid_nested_dissection, grid_shape_from_coords

        if coords is None:
            raise ValueError(f"{ordering} needs node coordinates")
        periodic = ordering == "ND_TORUS"
        perm = grid_nested_dissection(grid_shape_from_coords(coords), nd_leaf, periodic)
    elif ordering == "ND_SPECTRAL":
        from src.solvers.ordering import spectral_nested_dissection

        log: list = []
        perm = spectral_nested_dissection(A, nd_leaf, log=log, **(nd_spectral or {}))
        sep_by_depth = np.bincount([d for d, _, _ in log], weights=[s for _, _, s in log])
        sep_by_depth = [int(v) for v in sep_by_depth]
    elif ordering == "ND_METIS":
        from src.solvers.ordering import metis_nested_dissection

        perm = metis_nested_dissection(A, **(nd_metis or {}))
    if perm is not None:
        A = A[perm][:, perm]
    lu = splu(
        A.tocsc(),
        permc_spec="NATURAL" if perm is not None else ordering,
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    setup = time.perf_counter() - t0
    t1 = time.perf_counter()
    L, U = lu.L, lu.U  # each access copies the factor: bookkeeping, not part of a solver's cost
    f_flops, s_flops = lu_flop_counts(L, U)
    cf, cs, cn = cholesky_flop_counts(L)
    nnz = int(L.nnz + U.nnz)
    del L, U
    count = time.perf_counter() - t1
    return DirectFactor(
        lu, ordering, nnz, setup, f_flops, s_flops, cf, cs, cn, perm, count, sep_by_depth
    )
