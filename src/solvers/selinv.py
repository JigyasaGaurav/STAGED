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
Sparse storage (072b, queue 161): `backend="sparse_jit"` keeps C on the pattern of L (same CSC
layout as L.data) and runs the recurrence in a numba kernel; C_{K K} entries are read from the
columns of K through a scatter map pos[row] -> index in K. Memory is O(nnz(L)) instead of n^2.
If L carries structural padding (entries with l = 0 outside the symbolic fill), C values there may
be wrong, but they are only ever multiplied by those zero l entries, so diag(C) stays exact.

Shifted-diagonal bound (all-target scores need q_i = (A^{-2})_ii): for 0 < h < lam0 <= lam_min(A),
    Q_i(h) = [(A - hI)^{-1} - (A + hI)^{-1}]_ii / (2h) = [(A^2 - h^2 I)^{-1}]_ii,
and per eigenvalue lam >= lam0: 1/lam^2 <= 1/(lam^2 - h^2) <= 1/(lam^2 (1 - h^2/lam0^2)), so
    (1 - h^2/lam0^2) Q_i(h) <= q_i <= Q_i(h).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import splu

SELINV_BACKENDS = ("dense", "sparse_jit", "supernodal")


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


def selected_inverse_diag(L: sp.csc_matrix, D: np.ndarray, backend: str = "dense") -> np.ndarray:
    """diag(A^{-1}) (n,) by the Takahashi recurrence on the filled pattern of L."""
    if backend == "dense":
        return _selinv_dense(L, D)
    if backend == "sparse_jit":
        return _selinv_sparse(L, D)
    if backend == "supernodal":
        return _selinv_supernodal(L, D)
    raise ValueError(f"unknown selinv backend {backend!r}; choose from {SELINV_BACKENDS}")


def _selinv_dense(L: sp.csc_matrix, D: np.ndarray) -> np.ndarray:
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


def _selinv_sparse(L: sp.csc_matrix, D: np.ndarray) -> np.ndarray:
    L = sp.csc_matrix(L)
    L.sort_indices()
    ip = L.indptr.astype(np.int64)
    ix = L.indices.astype(np.int64)
    n = D.size
    if ip[-1] == 0 or not np.array_equal(ix[ip[:-1]], np.arange(n)):
        raise ValueError("L must store its diagonal first in every column (lower triangular CSC)")
    Cx = _takahashi_csc(ip, ix, L.data.astype(np.float64), np.asarray(D, dtype=np.float64))
    return Cx[ip[:-1]]  # diagonal entries (n,)


@njit(cache=True)
def _takahashi_csc(ip, ix, lx, D):  # pragma: no cover - compiled
    n = D.size
    Cx = np.zeros(lx.size)  # C on L's pattern, (nnz(L),)
    pos = -np.ones(n, dtype=np.int64)  # scatter map row -> index in K_j
    acc = np.zeros(n)
    for j in range(n - 1, -1, -1):
        lo, hi = ip[j] + 1, ip[j + 1]  # skip the stored unit diagonal
        m = hi - lo
        if m == 0:
            Cx[ip[j]] = 1.0 / D[j]
            continue
        kmax = ix[hi - 1]
        for t in range(m):
            pos[ix[lo + t]] = t
            acc[t] = 0.0
        # acc_a = -sum_b C[K_a, K_b] l_b; C is symmetric and column K_b stores C[r, K_b] for r > K_b
        for tb in range(m):
            kb = ix[lo + tb]
            lb = lx[lo + tb]
            p0 = ip[kb]
            acc[tb] -= Cx[p0] * lb  # diagonal C[kb, kb]
            for p in range(p0 + 1, ip[kb + 1]):
                r = ix[p]
                if r > kmax:
                    break
                ta = pos[r]
                if ta >= 0:
                    c = Cx[p]
                    acc[ta] -= c * lb
                    acc[tb] -= c * lx[lo + ta]
        s = 0.0
        for t in range(m):
            Cx[lo + t] = acc[t]
            s += lx[lo + t] * acc[t]
            pos[ix[lo + t]] = -1
        Cx[ip[j]] = 1.0 / D[j] - s
    return Cx


def supernode_partition(L: sp.csc_matrix) -> np.ndarray:
    """Start columns of maximal chains with nested patterns, (n_super + 1,) ending in n (176).

    Columns j and j+1 share a supernode when struct(L[j+1:, j]) = {j+1} + struct(L[j+2:, j+1]),
    so every column of a supernode s..e has the dense block s..e plus one shared row set R > e.
    """
    L = sp.csc_matrix(L)
    L.sort_indices()
    return _supernode_starts(L.indptr.astype(np.int64), L.indices.astype(np.int64), L.shape[0])


@njit(cache=True)
def _supernode_starts(ip, ix, n):  # pragma: no cover - compiled
    starts = [0]
    for j in range(n - 1):
        cj, cn = ip[j + 1] - ip[j], ip[j + 2] - ip[j + 1]  # counts incl. diagonal
        same = cj == cn + 1 and cj > 1 and ix[ip[j] + 1] == j + 1
        if same:
            for t in range(cn):
                if ix[ip[j] + 1 + t] != ix[ip[j + 1] + t]:
                    same = False
                    break
        if not same:
            starts.append(j + 1)
    starts.append(n)
    return np.array(starts, dtype=np.int64)


def _selinv_supernodal(L: sp.csc_matrix, D: np.ndarray) -> np.ndarray:
    L = sp.csc_matrix(L)
    L.sort_indices()
    ip = L.indptr.astype(np.int64)
    ix = L.indices.astype(np.int64)
    n = D.size
    if ip[-1] == 0 or not np.array_equal(ix[ip[:-1]], np.arange(n)):
        raise ValueError("L must store its diagonal first in every column (lower triangular CSC)")
    sn = _supernode_starts(ip, ix, n)
    return _takahashi_supernodal(ip, ix, L.data.astype(np.float64), np.asarray(D, np.float64), sn)


@njit(cache=True)
def _takahashi_supernodal(ip, ix, lx, D, sn):  # pragma: no cover - compiled
    """Block Takahashi per supernode J = s..e with shared rows R (Lin et al. 2011, Alg. 2):
    Lhat = L_RJ L_JJ^{-1},  C_RJ = -C_RR Lhat,  C_JJ = L_JJ^{-T} D_J^{-1} L_JJ^{-1} - Lhat' C_RJ.
    C is stored per supernode as a dense (w + |R|, w) block [C_JJ; C_RJ]; C_RR is gathered from
    the blocks of the later supernodes that own R's columns (R is a clique of the filled graph).
    """
    n = D.size
    ns = sn.size - 1
    owner = np.empty(n, dtype=np.int64)  # column -> supernode
    off = np.zeros(ns + 1, dtype=np.int64)  # offsets into the flat C store
    for k in range(ns):
        s, e = sn[k], sn[k + 1]
        owner[s:e] = k
        w = e - s
        m = ip[s + 1] - ip[s] - w  # |R|: rows below the dense block
        off[k + 1] = off[k] + (w + m) * w
    Cflat = np.zeros(off[ns])
    pos = -np.ones(n, dtype=np.int64)
    diag = np.empty(n)
    for k in range(ns - 1, -1, -1):
        s, e = sn[k], sn[k + 1]
        w = e - s
        p0 = ip[s] + w  # start of R in column s
        m = ip[s + 1] - p0
        R = ix[p0 : ip[s + 1]]
        Ljj = np.zeros((w, w))
        Lrj = np.empty((m, w))
        for c in range(w):
            q = ip[s + c]
            for t in range(w - c):  # rows s+c..e-1 of column s+c (dense by construction)
                Ljj[c + t, c] = lx[q + t]
            for t in range(m):
                Lrj[t, c] = lx[q + w - c + t]
        Linv = np.linalg.inv(Ljj)  # (w, w), unit lower triangular
        Dinv = 1.0 / D[s:e]
        Cjj = (Linv.T * Dinv) @ Linv  # (w, w): L_JJ^{-T} D_J^{-1} L_JJ^{-1}
        blk = Cflat[off[k] : off[k + 1]].reshape(w + m, w)
        if m > 0:
            Lhat = Lrj @ Linv  # (m, w)
            G = np.zeros((m, m))  # C_RR gathered
            b = 0
            while b < m:
                kk = owner[R[b]]
                sK, eK = sn[kk], sn[kk + 1]
                wK = eK - sK
                pK = ip[sK] + wK
                mK = ip[sK + 1] - pK
                for t in range(mK):
                    pos[ix[pK + t]] = wK + t
                bK = Cflat[off[kk] : off[kk + 1]].reshape(wK + mK, wK)
                b1 = b
                while b1 < m and R[b1] < eK:
                    b1 += 1
                for bb in range(b, b1):
                    cb = R[bb] - sK
                    for a in range(bb, m):
                        r = R[a]
                        la = r - sK if r < eK else pos[r]
                        if la >= 0:
                            v = bK[la, cb]
                            G[a, bb] = v
                            G[bb, a] = v
                for t in range(mK):
                    pos[ix[pK + t]] = -1
                b = b1
            Crj = -(G @ Lhat)  # (m, w)
            Cjj -= Lhat.T @ Crj
            blk[w:, :] = Crj
        blk[:w, :] = Cjj
        for c in range(w):
            diag[s + c] = Cjj[c, c]
    return diag


def warmup_selinv(backend: str) -> float:
    """Compile (or load the cached) JIT kernel on a 2x2 problem; returns seconds spent."""
    import time

    t = time.perf_counter()
    if backend in ("sparse_jit", "supernodal"):
        A = sp.csc_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]]))
        selected_inverse_diag(*ldl_natural(A), backend=backend)
    return time.perf_counter() - t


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
    return _rank_one_terms(v_c, u_c, 1.0 / (sigma2 + d_j), gamma)


def _rank_one_terms(
    v_c: np.ndarray, u_c: np.ndarray, beta: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Changes of d_i, q_i for C+ = C - beta v v' (beta < 0: removal), (m,) -> (m,), (m,)."""
    return -beta * v_c**2, -2.0 * beta * v_c * u_c + beta**2 * gamma * v_c**2


def removal_delta(
    v_c: np.ndarray, u_c: np.ndarray, d_j: float, gamma: float, sigma2: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact changes of d_i, q_i and the trace loss after REMOVING an observed station j (074).

    A- = A - e_j e_j' / sigma2 gives C- = C + v v' / a, v = C e_j, a = sigma2 - C_jj > 0 (the
    posterior variance at an observed site is below sigma2). With u = C W v, gamma = v'W v:
        d_i- = d_i + v_i^2 / a,  q_i- = q_i + 2 v_i u_i / a + gamma v_i^2 / a^2,  loss = gamma / a.
    Same algebra as `carry_delta` with beta = -1/a.
    """
    a = sigma2 - d_j
    if not a > 0:
        raise ValueError(f"sigma2 - C_jj = {a} <= 0: j is not an observed site")
    dd, dq = _rank_one_terms(v_c, u_c, -1.0 / a, gamma)
    return dd, dq, gamma / a


def shifted_q_bounds(
    diag_minus: np.ndarray, diag_plus: np.ndarray, h: float, lam0: float
) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) on q_i = (A^{-2})_ii from diag((A -+ hI)^{-1}); needs 0 < h < lam0."""
    if not 0 < h < lam0:
        raise ValueError("need 0 < h < lam0 <= lambda_min(A)")
    Q = (diag_minus - diag_plus) / (2.0 * h)
    return (1.0 - h**2 / lam0**2) * Q, Q
