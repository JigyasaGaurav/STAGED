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
"""

from __future__ import annotations

import numpy as np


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
