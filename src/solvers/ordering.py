"""Fill-reducing orderings that SuperLU does not provide.

Geometric nested dissection on d-dimensional grids (George, "Nested dissection of a regular
finite element mesh", SIAM J. Numer. Anal. 1973): split the box along its longest axis at the
middle plane, order the two halves recursively, and the plane (a vertex separator for 5- and
7-point stencils: neighbours differ by one step along one axis) last. Fill is O(n log n) in 2D
and O(n^{4/3}) in 3D, the optimal orders for these meshes.

On a torus (periodic grid) one middle plane is not a separator: the wrap-around edges join the
two halves through the box faces. While a box still spans a periodic axis in full, the
periodic variant cuts that axis with two planes (the first slice and the middle slice), which
leaves two open slabs; from then on that axis is open and single planes suffice.

Spectral nested dissection needs no coordinates: split each (connected) subgraph at the median
of its Fiedler vector (eigenvector of the second-smallest Laplacian eigenvalue; Pothen, Simon
and Liou, SIAM J. Matrix Anal. Appl. 1990), take the smaller of the two boundary vertex sets as
the separator, recurse on the rest, separator last.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, lobpcg


def grid_shape_from_coords(coords: np.ndarray) -> tuple[int, ...]:
    """Recover (side,)*dim from grid coordinates (n, dim) as built by `grid_graph`.

    Raises if the nodes are not the C-ordered lattice, so ND is never applied to a non-grid.
    """
    n, dim = coords.shape
    side = int(round(n ** (1.0 / dim)))
    if side**dim != n:
        raise ValueError("ND_GRID ordering needs a full side^dim grid")
    lat = np.rint(coords * (side - 1)).astype(np.int64)[:, ::-1]  # (n, dim), axis order
    if np.any(np.ravel_multi_index(lat.T, (side,) * dim) != np.arange(n)):
        raise ValueError("ND_GRID ordering needs grid_graph's node numbering")
    return (side,) * dim


def grid_nested_dissection(
    shape: tuple[int, ...], leaf: int = 2, periodic: bool = False
) -> np.ndarray:
    """Elimination order (a permutation of range(prod(shape))): halves first, separator last.

    Boxes with every side <= leaf are kept in natural order. Leaf 2 = leaf 1 and is best on
    3D grids side 10-32 (leaf 8 costs 1.1-2x more Cholesky flops; doc 012).
    periodic=True treats every axis as wrapping (torus): an axis the box spans in full is cut
    by two planes (start and middle slice), so the two halves share no wrap edge.
    """
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    out: list[np.ndarray] = []

    def rec(box: tuple[slice, ...]) -> None:
        lens = [s.stop - s.start for s in box]
        if min(lens) <= 0:
            return
        if max(lens) <= leaf:
            out.append(idx[box].ravel())
            return
        a = int(np.argmax(lens))
        mid = box[a].start + lens[a] // 2
        lo, sep, hi = list(box), list(box), list(box)
        lo[a], sep[a] = slice(box[a].start, mid), slice(mid, mid + 1)
        hi[a] = slice(mid + 1, box[a].stop)
        # A box spanning a periodic axis in full (side >= 3) has wrap edges between its first
        # and last slice along a; drop the first slice into the separator as well.
        wrap = periodic and lens[a] == shape[a] and lens[a] >= 3
        if wrap:
            lo[a] = slice(box[a].start + 1, mid)
            first = list(box)
            first[a] = slice(box[a].start, box[a].start + 1)
        rec(tuple(lo))
        rec(tuple(hi))
        if wrap:
            out.append(idx[tuple(first)].ravel())
        out.append(idx[tuple(sep)].ravel())

    rec(tuple(slice(0, s) for s in shape))
    perm = np.concatenate(out)
    assert perm.size == idx.size
    return perm


def fiedler_vectors(
    G: sp.csr_matrix,
    n_vec: int = 1,
    dense_max: int = 1500,
    eig_solver: str = "shift_invert",
    seed: int = 0,
    lobpcg_tol: float = 1e-6,
    lobpcg_maxiter: int = 200,
) -> np.ndarray:
    """Eigenvectors 2..n_vec+1 (ascending eigenvalue) of the unweighted Laplacian of connected G.

    Returns (n, m) with m = min(n_vec, n - 1). Dense subset eigh (LAPACK evr, only the lowest
    n_vec + 1 pairs) up to dense_max nodes. Above that:
      shift_invert: Lanczos on (L - sigma I)^{-1}, sigma = -1e-3 (L - sigma I is SPD, so its LU
        is stable); the LU fill grows like n^{4/3} on 3D grids.
      lobpcg_amg: LOBPCG on L with a smoothed-aggregation AMG preconditioner built on L + 1e-3 I
        (shift only for the preconditioner: L is singular). The constant vector is passed as a
        constraint, so LOBPCG returns the lowest nontrivial pairs directly. O(n) per iteration.
        Stops at residual lobpcg_tol or lobpcg_maxiter iterations.
    """
    n = G.shape[0]
    m = min(n_vec, n - 1)
    P = (G != 0).astype(np.float64)  # (n, n) pattern, unweighted
    L = (sp.diags(np.asarray(P.sum(axis=1)).ravel()) - P).tocsr()
    if n <= dense_max:
        _, V = scipy.linalg.eigh(L.toarray(), subset_by_index=[0, m], driver="evr")  # (n, m+1)
        return V[:, 1 : m + 1]
    rng = np.random.default_rng(seed)
    if eig_solver == "shift_invert":
        w, V = eigsh(L.tocsc(), k=m + 1, sigma=-1e-3, which="LM", v0=rng.standard_normal(n))
        return V[:, np.argsort(w)[1 : m + 1]]
    if eig_solver == "lobpcg_amg":
        import pyamg

        ml = pyamg.smoothed_aggregation_solver((L + 1e-3 * sp.eye(n)).tocsr())
        M = ml.aspreconditioner(cycle="V")
        Y = np.ones((n, 1)) / np.sqrt(n)  # (n, 1) null vector of L, excluded
        X = rng.standard_normal((n, m))  # (n, m) start block
        w, V = lobpcg(L, X, M=M, Y=Y, largest=False, tol=lobpcg_tol, maxiter=lobpcg_maxiter)
        return V[:, np.argsort(w)]
    raise ValueError(f"unknown eig_solver {eig_solver!r}")


def _median_split(sub: sp.csr_matrix, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split at the median of f; returns (side mask V2, separator indices).

    The separator is the smaller of {V1 nodes with a V2 neighbour} and {V2 nodes with a V1
    neighbour}, so removing it disconnects V1 minus S from V2 minus S.
    """
    k = sub.shape[0]
    side = f > np.median(f)  # (k,) True = V2
    if side.all() or not side.any():  # degenerate split (many ties): fall back to halves
        side = np.zeros(k, dtype=bool)
        side[np.argsort(f, kind="stable")[k // 2 :]] = True
    S = sub.tocoo()
    cut = side[S.row] != side[S.col]  # edges crossing the split
    b1 = np.unique(S.row[cut & ~side[S.row]])  # V1 nodes touching V2
    b2 = np.unique(S.row[cut & side[S.row]])  # V2 nodes touching V1
    return side, (b1 if b1.size <= b2.size else b2)


def metis_nested_dissection(
    A: sp.spmatrix,
    seed: int = 0,
    nseps: int = 1,
    niter: int = 10,
    ccorder: bool = False,
) -> np.ndarray:
    """Elimination order from METIS multilevel nested dissection (METIS_NodeND via pymetis).

    The graph is the off-diagonal pattern of A. METIS returns (perm, iperm) with row i of the
    permuted matrix = row perm[i] of A, the same convention as A[perm][:, perm] here.
    nseps = separators tried per bisection (best kept); ccorder = order components separately.
    """
    import pymetis

    G = sp.csr_matrix(A, copy=True)
    G.setdiag(0.0)
    G.eliminate_zeros()
    adj = pymetis.CSRAdjacency(G.indptr.astype(np.int64), G.indices.astype(np.int64))
    opts = pymetis.Options(seed=int(seed), nseps=int(nseps), niter=int(niter), ccorder=int(ccorder))
    perm, _ = pymetis.nested_dissection(adjacency=adj, options=opts)
    perm = np.asarray(perm, dtype=np.int64)  # (n,) new position -> old index
    assert perm.size == G.shape[0] and np.unique(perm).size == perm.size
    return perm


def spectral_nested_dissection(
    A: sp.spmatrix,
    leaf: int = 8,
    dense_max: int = 1500,
    n_candidates: int = 1,
    eig_solver: str = "shift_invert",
    log: list | None = None,
    lobpcg_tol: float = 1e-6,
    lobpcg_maxiter: int = 200,
) -> np.ndarray:
    """Elimination order from recursive Fiedler bisection of the graph of A (coordinates unused).

    Each connected subgraph with more than `leaf` nodes is split at the median of a low Laplacian
    eigenvector (see _median_split). n_candidates > 1 tries eigenvectors 2..n_candidates+1 and
    keeps the split with the smallest separator: on symmetric graphs (cubes) the Fiedler value is
    multiple, any vector of the eigenspace is returned, and a single one can cut diagonally.
    Pieces are ordered recursively, S last. Disconnected pieces are ordered component by component.
    If `log` is a list, one (depth, piece size, separator size) tuple is appended per split.
    """
    G = sp.csr_matrix(A, copy=True)
    G.setdiag(0.0)
    G.eliminate_zeros()
    out: list[np.ndarray] = []

    def rec(nodes: np.ndarray, depth: int) -> None:
        if nodes.size <= leaf:
            out.append(nodes)
            return
        sub = G[nodes][:, nodes].tocsr()
        ncomp, lab = connected_components(sub, directed=False)
        if ncomp > 1:
            for c in range(ncomp):
                rec(nodes[lab == c], depth)
            return
        V = fiedler_vectors(
            sub, n_candidates, dense_max, eig_solver, 0, lobpcg_tol, lobpcg_maxiter
        )  # (k, m)
        splits = [_median_split(sub, V[:, j]) for j in range(V.shape[1])]
        side, sep = min(splits, key=lambda t: t[1].size)
        if log is not None:
            log.append((depth, int(nodes.size), int(sep.size)))
        keep = np.ones(nodes.size, dtype=bool)
        keep[sep] = False
        rec(nodes[keep & ~side], depth + 1)
        rec(nodes[keep & side], depth + 1)
        out.append(nodes[sep])

    rec(np.arange(G.shape[0]), 0)
    perm = np.concatenate(out)
    assert perm.size == G.shape[0] and np.unique(perm).size == perm.size
    return perm
