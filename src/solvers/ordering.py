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
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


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


def fiedler_vector(G: sp.csr_matrix, dense_max: int = 1500, seed: int = 0) -> np.ndarray:
    """Eigenvector of the second-smallest eigenvalue of the unweighted Laplacian of connected G.

    Dense eigh up to dense_max nodes; above, shift-invert Lanczos around a small negative shift
    (L - sigma I is SPD for sigma < 0, so its LU is stable).
    """
    n = G.shape[0]
    P = (G != 0).astype(np.float64)  # (n, n) pattern, unweighted
    L = sp.diags(np.asarray(P.sum(axis=1)).ravel()) - P
    if n <= dense_max:
        _, V = np.linalg.eigh(L.toarray())  # ascending
        return V[:, 1]
    v0 = np.random.default_rng(seed).standard_normal(n)
    w, V = eigsh(L.tocsc(), k=2, sigma=-1e-3, which="LM", v0=v0)
    return V[:, np.argsort(w)[1]]


def spectral_nested_dissection(A: sp.spmatrix, leaf: int = 8, dense_max: int = 1500) -> np.ndarray:
    """Elimination order from recursive Fiedler bisection of the graph of A (coordinates unused).

    Each connected subgraph with more than `leaf` nodes is split at the median of its Fiedler
    vector into V1, V2; the vertex separator S is the smaller of {V1 nodes with a V2 neighbour}
    and {V2 nodes with a V1 neighbour}, so removing S disconnects V1 minus S from V2 minus S.
    Pieces are ordered recursively, S last. Disconnected pieces are ordered component by component.
    """
    G = sp.csr_matrix(A, copy=True)
    G.setdiag(0.0)
    G.eliminate_zeros()
    out: list[np.ndarray] = []

    def rec(nodes: np.ndarray) -> None:
        if nodes.size <= leaf:
            out.append(nodes)
            return
        sub = G[nodes][:, nodes].tocsr()
        ncomp, lab = connected_components(sub, directed=False)
        if ncomp > 1:
            for c in range(ncomp):
                rec(nodes[lab == c])
            return
        f = fiedler_vector(sub, dense_max)
        side = f > np.median(f)  # (k,) True = V2
        if side.all() or not side.any():  # degenerate split (many ties): fall back to halves
            side = np.zeros(nodes.size, dtype=bool)
            side[np.argsort(f, kind="stable")[nodes.size // 2 :]] = True
        S = sub.tocoo()
        cut = side[S.row] != side[S.col]  # edges crossing the split
        b1 = np.unique(S.row[cut & ~side[S.row]])  # V1 nodes touching V2
        b2 = np.unique(S.row[cut & side[S.row]])  # V2 nodes touching V1
        sep = b1 if b1.size <= b2.size else b2
        keep = np.ones(nodes.size, dtype=bool)
        keep[sep] = False
        rec(nodes[keep & ~side])
        rec(nodes[keep & side])
        out.append(nodes[sep])

    rec(np.arange(G.shape[0]))
    perm = np.concatenate(out)
    assert perm.size == G.shape[0] and np.unique(perm).size == perm.size
    return perm
