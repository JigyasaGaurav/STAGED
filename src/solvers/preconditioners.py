"""SPD preconditioners for PCG. Each maps a block of residuals (n, k) -> (n, k)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular


class Preconditioner(Protocol):
    name: str

    def apply(self, R: np.ndarray) -> np.ndarray: ...


class Identity:
    name = "none"

    def apply(self, R: np.ndarray) -> np.ndarray:
        return R.copy()


class Jacobi:
    """M = diag(A)."""

    name = "jacobi"

    def __init__(self, A: sp.csr_matrix) -> None:
        self.inv_diag = 1.0 / A.diagonal()  # (n,)

    def apply(self, R: np.ndarray) -> np.ndarray:
        return self.inv_diag[:, None] * R  # (n, k)


class ConstantCoarse:
    """Jacobi with a one-vector coarse space u = 1/sqrt(n) (the soft mode of L + tau I).

    balancing (Mandel's BNN / A-DEF2 form):  M^-1 = P^T D^-1 P + u u^T / a
    additive:                                M^-1 = D^-1 + u u^T / a
    with a = u^T A u, P = I - A u u^T / a. Both are SPD. Balancing removes the constant
    mode from the PCG spectrum (Frank & Vuik 2001; Tang et al. 2009), so the effective
    condition number drops from ~lambda_max/tau towards ~lambda_max/(lambda_2 + tau).
    Cost: one matvec A u at build, O(n k) vector work per apply (no extra sparse product).
    """

    def __init__(self, A: sp.csr_matrix, balancing: bool) -> None:
        n = A.shape[0]
        self.name = "jacobi_bnn" if balancing else "jacobi_add"
        self.inv_diag = 1.0 / A.diagonal()  # (n,)
        self.u = np.full(n, 1.0 / np.sqrt(n))
        self.Au = A @ self.u  # (n,)
        self.a = float(self.u @ self.Au)
        self.balancing = balancing

    def apply(self, R: np.ndarray) -> np.ndarray:
        c = (self.u @ R) / self.a  # (k,) coarse solve u^T r / a
        if not self.balancing:
            return self.inv_diag[:, None] * R + np.outer(self.u, c)  # (n, k)
        Z = self.inv_diag[:, None] * (R - np.outer(self.Au, c))  # D^-1 P r
        return Z - np.outer(self.u, (self.Au @ Z) / self.a) + np.outer(self.u, c)  # P^T ... + u c


class SSOR:
    """Symmetric SOR: M = (D + wL) D^{-1} (D + wU) / (w (2 - w)), SPD for 0 < w < 2.

    Applied with two sparse triangular solves per column, so it costs roughly two
    extra sparse products per PCG iteration. That cost is logged separately.
    """

    name = "ssor"

    def __init__(self, A: sp.csr_matrix, omega: float) -> None:
        if not 0.0 < omega < 2.0:
            raise ValueError("SSOR needs 0 < omega < 2")
        d = A.diagonal()
        self.d = d
        self.omega = omega
        self.lower = (sp.diags(d) + omega * sp.tril(A, k=-1)).tocsr()
        self.upper = (sp.diags(d) + omega * sp.triu(A, k=1)).tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        y = spsolve_triangular(self.lower, R, lower=True)  # (n, k)
        y = self.d[:, None] * y
        z = spsolve_triangular(self.upper, y, lower=False)
        return self.omega * (2.0 - self.omega) * z


def ic0_factor(A: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """Zero-fill incomplete LDL': unit lower L with the pattern of tril(A, -1), D > 0. (059)

    Row-oriented: for row i and each j < i in its pattern (ascending),
        L_ij = (A_ij - sum_{k < j, k in pat(i) and pat(j)} L_ik D_k L_jk) / D_j,
        D_i  = A_ii - sum_{k < i} L_ik^2 D_k.
    Fill outside the pattern is dropped. For an SPD M-matrix (our s(L + tau I) + diag(obs))
    the pivots stay positive (Meijerink & van der Vorst 1977); we check and raise otherwise.
    Python loop over rows: O(n * deg^2) work, timed as setup by the caller.
    """
    A = sp.csr_matrix(A)
    A.sort_indices()
    n = A.shape[0]
    rows: list[dict[int, float]] = []  # strictly-lower entries of L per row
    D = np.empty(n)
    ip, ix, dv = A.indptr, A.indices, A.data
    for i in range(n):
        cols, vals = ix[ip[i] : ip[i + 1]], dv[ip[i] : ip[i + 1]]
        Li: dict[int, float] = {}
        dii = 0.0
        for j, a in zip(cols.tolist(), vals.tolist(), strict=True):
            if j < i:
                Lj = rows[j]
                s = a
                for k, lik in Li.items():  # k < j (ascending fill of Li)
                    ljk = Lj.get(k)
                    if ljk is not None:
                        s -= lik * D[k] * ljk
                Li[j] = s / D[j]
            elif j == i:
                dii = a
        D[i] = dii - sum(v * v * D[k] for k, v in Li.items())
        if not D[i] > 0.0:
            raise np.linalg.LinAlgError(f"IC(0) pivot {D[i]} <= 0 at row {i}")
        rows.append(Li)
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(r) + 1 for r in rows])
    indices = np.empty(indptr[-1], dtype=np.int64)
    data = np.empty(indptr[-1])
    for i, r in enumerate(rows):
        a, b = indptr[i], indptr[i + 1]
        indices[a : b - 1] = list(r.keys())
        data[a : b - 1] = list(r.values())
        indices[b - 1], data[b - 1] = i, 1.0  # unit diagonal stored explicitly
    L = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    return L, D


class IC0:
    """Zero-fill incomplete Cholesky M = L D L' (see `ic0_factor`), two triangular solves per apply.

    Same apply cost structure as SSOR (two sparse triangular solves); its quality is the
    textbook middle ground between Jacobi (drop everything) and a complete factor (keep all fill).
    The certificate is untouched: it uses true residuals of A, never M.
    """

    name = "ic0"

    def __init__(self, A: sp.csr_matrix) -> None:
        self.L, self.D = ic0_factor(A)
        self.LT = self.L.T.tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        y = spsolve_triangular(self.L, R, lower=True, unit_diagonal=True)  # (n, k)
        y = y / self.D[:, None]
        return spsolve_triangular(self.LT, y, lower=False, unit_diagonal=True)


class AMG:
    """One smoothed-aggregation algebraic multigrid V-cycle (pyamg) as M^{-1}.

    Symmetric smoothing (pyamg's default symmetric Gauss-Seidel pre/post sweeps) keeps the
    V-cycle a symmetric positive definite operator, as PCG requires. Applied column by
    column. Cycle complexity (work per apply in fine-level matvecs) is stored for logging.
    """

    name = "amg"

    def __init__(self, A: sp.csr_matrix, max_coarse: int = 10) -> None:
        import pyamg

        self.ml = pyamg.smoothed_aggregation_solver(
            A.tocsr(), symmetry="symmetric", max_coarse=max_coarse
        )
        self.M = self.ml.aspreconditioner(cycle="V")
        self.cycle_complexity = float(self.ml.cycle_complexity(cycle="V"))

    def apply(self, R: np.ndarray) -> np.ndarray:
        Z = np.empty_like(R)  # (n, k)
        for j in range(R.shape[1]):
            Z[:, j] = self.M.matvec(R[:, j])
        return Z


def build_preconditioner(cfg: dict[str, Any], A: sp.csr_matrix) -> Preconditioner:
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(A, float(cfg.get("omega", 1.0)))
    if kind in ("jacobi_bnn", "jacobi_add"):
        return ConstantCoarse(A, balancing=kind == "jacobi_bnn")
    if kind == "ic0":
        return IC0(A)
    if kind == "amg":
        return AMG(A, int(cfg.get("max_coarse", 10)))
    raise ValueError(f"unknown preconditioner: {kind}")
