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
    ordering "rcm" factors P A P' with reverse Cuthill-McKee P (graphs whose node ids carry no
    spatial order, e.g. stations); "natural" keeps the given order.
    """

    name = "ic0"

    def __init__(self, A: sp.csr_matrix, omega: float = 0.0, ordering: str = "natural") -> None:
        self.perm = None
        if ordering == "rcm":
            from scipy.sparse.csgraph import reverse_cuthill_mckee

            self.perm = reverse_cuthill_mckee(sp.csr_matrix(A), symmetric_mode=True)
            A = sp.csr_matrix(A)[self.perm][:, self.perm]
        elif ordering != "natural":
            raise ValueError(f"unknown IC0 ordering: {ordering}")
        if omega == 0.0:
            self.L, self.D = ic0_factor(A)
        else:
            self.L, self.D = mic0_factor(A, omega)
            self.name = "mic0"
        self.LT = self.L.T.tocsr()

    def apply(self, R: np.ndarray) -> np.ndarray:
        Rp = R if self.perm is None else R[self.perm]  # (n, k) in factor order
        y = spsolve_triangular(self.L, Rp, lower=True, unit_diagonal=True)
        y = y / self.D[:, None]
        z = spsolve_triangular(self.LT, y, lower=False, unit_diagonal=True)
        if self.perm is None:
            return z
        out = np.empty_like(z)
        out[self.perm] = z  # M^-1 = P' (L D L')^-1 P
        return out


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


def split_long_edges(
    A: sp.csr_matrix, coords: np.ndarray, radius: float
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Split the off-diagonal entries of A into local and long edges by coordinate length.

    An edge is long when its Euclidean length exceeds `radius` times the median edge length
    (on a grid with a few long links the median is the grid spacing). Returns (A_local, u, v, w):
    A with the long entries a_uv = -w zeroed (diagonal untouched), and the long edges u < v
    with weights w = -a_uv >= 0.
    """
    U = sp.triu(A, k=1).tocoo()
    length = np.linalg.norm(coords[U.row] - coords[U.col], axis=1)  # (n_edges,)
    is_long = length > radius * np.median(length)
    u, v, w = U.row[is_long], U.col[is_long], -U.data[is_long]
    drop = sp.coo_matrix((w, (u, v)), shape=A.shape)
    A_local = (A + drop + drop.T).tocsr()  # a_uv = -w -> 0
    A_local.eliminate_zeros()
    return A_local, u, v, w


class SupportGraph:
    """Support-graph preconditioner: M = P, with P = A minus its long edges, factored once.

    A = L_G + D (D = tau I + observation diagonal) with L_G a weighted Laplacian. Removing the
    Laplacian of the long edges gives P = A - sum_e w_e b_e b_e^T (b_e = e_u - e_v), so
    A = P + U U^T with U = [sqrt(w_e) b_e] and P^{-1} A has eigenvalues >= 1 (drop mode).
    `lump` keeps the dropped weight on the diagonal instead (only the off-diagonals are removed):
    P = A + sum_e w_e (e_u + e_v)(e_u + e_v)^T >= A, eigenvalues of P^{-1} A in (0, 1].
    Both P are SPD (lambda_min(P) >= tau in drop mode), so PCG and the certificate (which uses
    only A's lambda_min floor) are unchanged. P has only local edges, so its nested-dissection
    factor stays small (049: the long edges are what blow up the fill). Apply = two triangular
    solves with the factor of P; cost per apply in matvec equivalents = Cholesky solve flops /
    (2 nnz(A)); the one-time factor flops are reported as setup_flops.
    """

    name = "support"

    def __init__(
        self, A: sp.csr_matrix, coords: np.ndarray, radius: float, mode: str, ordering: str
    ) -> None:
        from src.solvers.direct import factorize

        if mode not in ("drop", "lump"):
            raise ValueError(f"unknown support mode {mode!r}")
        P, u, v, w = split_long_edges(A, coords, radius)
        if mode == "lump":
            P = (P + sp.coo_matrix((w, (u, u)), shape=A.shape)
                 + sp.coo_matrix((w, (v, v)), shape=A.shape)).tocsr()  # fmt: skip
        else:  # drop: also remove the long edges' diagonal contribution
            n = A.shape[0]
            d = (np.bincount(u, w, n) + np.bincount(v, w, n)).astype(np.float64)  # (n,)
            P = (P - sp.diags(d)).tocsr()
        self.fac = factorize(P, ordering)
        self.n_long = int(u.size)
        self.matvec_equiv = self.fac.chol_solve_flops_per_rhs / (2.0 * A.nnz)
        self.setup_flops = self.fac.chol_factor_flops
        self.info = {
            "precond_n_long": self.n_long,
            "precond_factor_nnz": self.fac.chol_nnz,
            "precond_factor_seconds": self.fac.setup_seconds,
            "precond_setup_flops": self.setup_flops,
            "precond_matvec_equiv": self.matvec_equiv,
        }

    def apply(self, R: np.ndarray) -> np.ndarray:
        perm = self.fac.perm
        if perm is None:
            return self.fac.lu.solve(np.ascontiguousarray(R))  # type: ignore[attr-defined]
        Z = np.empty_like(R)
        Z[perm] = self.fac.lu.solve(np.ascontiguousarray(R[perm]))  # type: ignore[attr-defined]
        return Z


def build_preconditioner(
    cfg: dict[str, Any], A: sp.csr_matrix, coords: np.ndarray | None = None
) -> Preconditioner:
    """Build cfg["kind"]; `support` needs node coordinates (to tell long from local edges)."""
    kind = cfg["kind"]
    if kind == "none":
        return Identity()
    if kind == "jacobi":
        return Jacobi(A)
    if kind == "ssor":
        return SSOR(A, float(cfg.get("omega", 1.0)))
    if kind == "ic0":
        return IC0(A, 0.0, cfg.get("ordering", "natural"))
    if kind == "mic0":
        return IC0(A, float(cfg.get("omega", 1.0)), cfg.get("ordering", "natural"))
    if kind == "amg":
        return AMG(A, int(cfg.get("max_coarse", 10)))
    if kind == "support":
        if coords is None:
            raise ValueError("support preconditioner needs node coordinates")
        return SupportGraph(
            A, coords, float(cfg.get("radius", 1.5)), cfg.get("mode", "drop"),
            cfg.get("ordering", "ND_METIS"),
        )  # fmt: skip
    raise ValueError(f"unknown preconditioner: {kind}")
