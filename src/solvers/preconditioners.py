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


def mic0_factor(A: sp.csr_matrix, omega: float = 1.0) -> tuple[sp.csr_matrix, np.ndarray]:
    """Relaxed modified IC(0) (Gustafsson 1978): zero fill, dropped fill moved to the diagonal.
    (061)

    Right-looking: eliminating k updates a_ij -= L_ik D_k L_jk for i, j > k in pat(k). An update
    at a position outside pat(A) is dropped and, scaled by omega, subtracted from both a_ii and
    a_jj. omega = 1 (MIC) gives L D L' 1 = A 1 (row sums kept); omega = 0 is plain IC(0).
    Pivots can shrink; we raise if one is <= 0.
    """
    A = sp.csr_matrix(A)
    A.sort_indices()
    n = A.shape[0]
    low = sp.tril(A, -1).tocsc()
    low.sort_indices()
    cols: list[dict[int, float]] = [
        dict(zip(low.indices[low.indptr[k] : low.indptr[k + 1]].tolist(),
                 low.data[low.indptr[k] : low.indptr[k + 1]].tolist(), strict=True))
        for k in range(n)
    ]  # fmt: skip
    d = A.diagonal().astype(float).copy()  # (n,) running pivots
    for k in range(n):
        dk = d[k]
        if not dk > 0.0:
            raise np.linalg.LinAlgError(f"MIC(0) pivot {dk} <= 0 at row {k}")
        ent = sorted(cols[k].items())  # rows i > k
        lk = [(i, a / dk) for i, a in ent]
        for p, (i, li) in enumerate(lk):
            d[i] -= li * dk * li
            for j, lj in lk[:p]:  # k < j < i
                upd = li * dk * lj
                cj = cols[j]
                if i in cj:
                    cj[i] -= upd
                elif omega != 0.0:  # dropped fill at (i, j): compensate both diagonals
                    d[i] -= omega * upd
                    d[j] -= omega * upd
        cols[k] = dict(lk)
    r = [i for k in range(n) for i in cols[k]] + list(range(n))
    c = [k for k in range(n) for _ in cols[k]] + list(range(n))
    v = [x for k in range(n) for x in cols[k].values()] + [1.0] * n
    return sp.csr_matrix((v, (r, c)), shape=(n, n)), d


class IC0:
    """Zero-fill incomplete Cholesky M = L D L' (see `ic0_factor`), two triangular solves per apply.

    Same apply cost structure as SSOR (two sparse triangular solves); its quality is the
    textbook middle ground between Jacobi (drop everything) and a complete factor (keep all fill).
    The certificate is untouched: it uses true residuals of A, never M.
    omega > 0 selects the relaxed modified variant (`mic0_factor`, name "mic0").
    """

    name = "ic0"

    def __init__(self, A: sp.csr_matrix, omega: float = 0.0) -> None:
        if omega == 0.0:
            self.L, self.D = ic0_factor(A)
        else:
            self.L, self.D = mic0_factor(A, omega)
            self.name = "mic0"
        self.LT = self.L.T.tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        y = spsolve_triangular(self.L, R, lower=True, unit_diagonal=True)  # (n, k)
        y = y / self.D[:, None]
        return spsolve_triangular(self.LT, y, lower=False, unit_diagonal=True)


class NeumannIC:
    """IC(0)/MIC(0) factors applied by truncated Neumann series instead of triangular solves. (065)

    With L = I - N (N strictly lower), L^-1 = I + N + N^2 + ... (finite: N is nilpotent).
    Truncating at s terms, T_s = I + N + ... + N^{s-1}, gives M_s^-1 = T_s' D^-1 T_s, which is
    SPD for every fixed s (v' M_s^-1 v = ||D^-1/2 T_s v||^2, T_s unit triangular), so PCG
    stays valid; the certificate uses true residuals of A as always. Each apply costs
    2 (s - 1) sparse matvecs with N and N' (Horner), which vectorize, unlike triangular solves
    (Anzt, Chow & Dongarra 2015, Jacobi sweeps for triangular solves).
    """

    name = "ic0_neumann"

    def __init__(self, A: sp.csr_matrix, omega: float = 0.0, sweeps: int = 2) -> None:
        if sweeps < 1:
            raise ValueError("sweeps must be >= 1")
        L, self.D = ic0_factor(A) if omega == 0.0 else mic0_factor(A, omega)
        self.N = (sp.eye(A.shape[0], format="csr") - L).tocsr()  # strictly lower
        self.NT = self.N.T.tocsr()
        self.s = int(sweeps)

    def _horner(self, Nm: sp.csr_matrix, V: np.ndarray) -> np.ndarray:
        Y = V
        for _ in range(self.s - 1):  # Y = V + N Y  ->  T_s V
            Y = V + Nm @ Y
        return Y

    def apply(self, R: np.ndarray) -> np.ndarray:
        Y = self._horner(self.N, R) / self.D[:, None]  # (n, k)
        return self._horner(self.NT, Y)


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
    if kind == "mic0":
        return IC0(A, float(cfg.get("omega", 1.0)))
    if kind == "ic0_neumann":
        return NeumannIC(A, float(cfg.get("omega", 0.0)), int(cfg.get("sweeps", 2)))
    if kind == "amg":
        return AMG(A, int(cfg.get("max_coarse", 10)))
    raise ValueError(f"unknown preconditioner: {kind}")
