"""Weighted graph families used as sparsity patterns for the GP precision.

Every builder returns a symmetric CSR adjacency `W` with nonnegative weights and zero
diagonal, plus node coordinates in the unit square (used for regional target sets).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def grid_graph(
    side: int,
    rng: np.random.Generator,
    weight_low: float,
    weight_high: float,
    dim: int = 2,
    h_power: float = 0.0,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Nearest-neighbour grid on side^dim nodes with i.i.d. uniform edge weights.

    h_power > 0 multiplies every weight by h^-h_power, h = 1/(side-1) the mesh width
    (h_power = 2: the h^-2 scaling of a finite-difference Laplacian on the unit cube, so the
    prior's correlation length stays fixed in physical units as the grid is refined and
    kappa(L + tau I) grows like h^-2). Weights are drawn before scaling, so for a given seed
    the graph differs from h_power = 0 only by that constant factor.

    dim=2 is the 5-point stencil, dim=3 the 7-point stencil (nested-dissection fill grows
    like n^{4/3} there instead of n log n). For dim=2 the edge order is right-then-down as
    before, so 2D graphs are unchanged for a given seed.
    """
    if dim not in (2, 3):
        raise ValueError("grid dim must be 2 or 3")
    n = side**dim
    idx = np.arange(n).reshape((side,) * dim)
    rows, cols = [], []
    for ax in reversed(range(dim)):  # last axis first: right, then down (then depth)
        lo, hi = [slice(None)] * dim, [slice(None)] * dim
        lo[ax], hi[ax] = slice(None, -1), slice(1, None)
        rows.append(idx[tuple(lo)].ravel())
        cols.append(idx[tuple(hi)].ravel())
    r_all, c_all = np.concatenate(rows), np.concatenate(cols)
    w = rng.uniform(weight_low, weight_high, size=r_all.size)
    if h_power:
        w = w * float(max(side - 1, 1)) ** h_power
    W = sp.coo_matrix((w, (r_all, c_all)), shape=(n, n))
    W = (W + W.T).tocsr()
    coords = np.stack(np.unravel_index(np.arange(n), (side,) * dim)[::-1], axis=1)  # (n, dim)
    return W, coords / max(side - 1, 1)  # x = last axis, as before


def periodic_grid_edges(side: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Edge list (u, v) of the side^dim torus: every node has degree 2*dim. Needs side >= 3."""
    if side < 3:
        raise ValueError("periodic grid needs side >= 3 (otherwise wrap edges duplicate)")
    idx = np.arange(side**dim).reshape((side,) * dim)
    us, vs = [], []
    for ax in reversed(range(dim)):  # same axis order as grid_graph
        us.append(idx.ravel())
        vs.append(np.roll(idx, -1, axis=ax).ravel())  # neighbour +1 along ax, wrapping
    return np.concatenate(us), np.concatenate(vs)


def double_edge_swaps(
    u: np.ndarray, v: np.ndarray, n_swaps: int, rng: np.random.Generator, max_tries: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Degree-preserving rewiring: (a,b),(c,d) -> (a,d),(c,b), rejecting loops/multi-edges.

    Edge k keeps its slot (so a weight indexed by k travels with it). Returns the new edge
    arrays and the number of accepted swaps (< n_swaps only if max_tries ran out).
    """
    u, v = u.copy(), v.copy()
    n_edges = u.size
    present = {(min(a, b), max(a, b)) for a, b in zip(u.tolist(), v.tolist(), strict=True)}
    done = tries = 0
    while done < n_swaps and tries < max_tries:
        tries += 1
        e1, e2 = rng.integers(n_edges, size=2)
        if e1 == e2:
            continue
        a, b = int(u[e1]), int(v[e1])
        c, d = (int(u[e2]), int(v[e2])) if rng.random() < 0.5 else (int(v[e2]), int(u[e2]))
        if len({a, b, c, d}) < 4:
            continue  # a shared endpoint would create a loop or keep a multi-edge
        new1, new2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if new1 in present or new2 in present:
            continue
        present -= {(min(a, b), max(a, b)), (min(c, d), max(c, d))}
        present |= {new1, new2}
        u[e1], v[e1], u[e2], v[e2] = a, d, c, b
        done += 1
    return u, v, done


def rewired_grid_graph(
    side: int,
    rng: np.random.Generator,
    weight_low: float,
    weight_high: float,
    dim: int = 3,
    rewire_frac: float = 0.0,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Periodic grid (torus) with round(rewire_frac * #edges) degree-preserving edge swaps.

    Every node keeps degree 2*dim and the edge-weight multiset is unchanged (weights travel
    with their edge slot), so the Gershgorin enclosure of L + tau I barely moves, while the
    hop geometry goes from lattice-like (ball volume ~ r^dim) to expander-like
    (~ (2 dim - 1)^r) as rewire_frac grows. Coordinates are the lattice positions, kept only
    to define target regions; after rewiring they no longer reflect graph distance.
    Weights are drawn before the swaps, so the q = 0 graph for a seed is the plain torus.
    """
    u, v = periodic_grid_edges(side, dim)
    w = rng.uniform(weight_low, weight_high, size=u.size)
    n_swaps = int(round(rewire_frac * u.size))
    if n_swaps:
        u, v, done = double_edge_swaps(u, v, n_swaps, rng, max_tries=50 * n_swaps)
        if done < n_swaps:
            raise RuntimeError(f"only {done}/{n_swaps} edge swaps accepted")
    n = side**dim
    W = sp.coo_matrix((w, (u, v)), shape=(n, n))
    W = (W + W.T).tocsr()
    coords = np.stack(np.unravel_index(np.arange(n), (side,) * dim)[::-1], axis=1)  # (n, dim)
    return W, coords / max(side - 1, 1)


def long_edges(
    coords: np.ndarray,
    n_edges: int,
    min_dist: float,
    rng: np.random.Generator,
    present: set[tuple[int, int]],
    max_tries: int,
    max_dist: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """n_edges distinct node pairs, new to `present`, with L1 distance in [min_dist, max_dist].

    Pairs are drawn uniformly at random and rejected if outside the band or already an edge, so
    the result is uniform over admissible pairs (the distance test draws no random numbers, so
    max_dist = inf reproduces the unbounded stream). Raises if max_tries runs out.
    """
    n = coords.shape[0]
    us, vs, seen = [], [], set(present)
    tries = 0
    while len(us) < n_edges:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"only {len(us)}/{n_edges} long edges after {max_tries} tries")
        a, b = (int(x) for x in rng.integers(n, size=2))
        key = (min(a, b), max(a, b))
        if a == b or key in seen:
            continue
        dist = np.abs(coords[a] - coords[b]).sum()
        if dist < min_dist or dist > max_dist:
            continue
        seen.add(key)
        us.append(a)
        vs.append(b)
    return np.asarray(us, dtype=np.int64), np.asarray(vs, dtype=np.int64)


def grid_long_graph(
    side: int,
    rng: np.random.Generator,
    weight_low: float,
    weight_high: float,
    dim: int = 3,
    long_frac: float = 0.0,
    min_dist_frac: float = 0.5,
    max_dist_frac: float = np.inf,
    max_tries_per_edge: int = 200,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Open grid plus round(long_frac * n) long-range edges (a small-world grid).

    Each extra edge joins two nodes at lattice L1 distance in [min_dist_frac, max_dist_frac] * side
    (a length band; 051: how fast the fill blow-up fades with link length), with a
    weight from the same uniform law as the grid edges. L stays a weighted graph Laplacian, so
    A = L + tau I + D_obs stays an SPD M-matrix with lambda_min >= tau. The grid part is drawn
    first, so long_frac = 0 gives exactly `grid_graph` for the same seed.
    """
    W, coords = grid_graph(side, rng, weight_low, weight_high, dim)
    n = W.shape[0]
    n_long = int(round(long_frac * n))
    if n_long == 0:
        return W, coords
    lattice = coords * max(side - 1, 1)  # (n, dim) integer lattice positions
    U = sp.triu(W, k=1).tocoo()
    present = set(zip(U.row.tolist(), U.col.tolist(), strict=True))
    u, v = long_edges(
        lattice,
        n_long,
        min_dist_frac * side,
        rng,
        present,
        max_tries_per_edge * n_long,
        max_dist_frac * side,
    )
    w = rng.uniform(weight_low, weight_high, size=n_long)
    E = sp.coo_matrix((w, (u, v)), shape=(n, n))
    return (W + E + E.T).tocsr(), coords


def knn_weights(
    pts: np.ndarray, k: int, lengthscale_factor: float, bandwidth: str = "global"
) -> sp.csr_matrix:
    """Symmetrized k-NN adjacency with Gaussian weights on points (n, d) -> (n, n).

    global: w_ij = exp(-|p_i - p_j|^2 / ell^2), ell = factor * median k-NN distance, so
        weights stay O(1) across sizes and units. Suits roughly uniform densities.
    local: self-tuning w_ij = exp(-|p_i - p_j|^2 / (factor^2 s_i s_j)), s_i = distance from i
        to its k-th neighbour (Zelnik-Manor & Perona, NIPS 2004). Needed for clustered real
        layouts, where a global ell makes remote nodes' weights underflow to 0 (isolated nodes
        then tie exactly at the prior score).
    """
    n = pts.shape[0]
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)  # (n, k+1); column 0 is the point itself
    dist, nbr = dist[:, 1:], nbr[:, 1:]  # (n, k)
    if bandwidth == "global":
        ell = lengthscale_factor * np.median(dist)
        w = np.exp(-((dist / ell) ** 2)).ravel()  # same rounding as before the refactor (006)
    elif bandwidth == "local":
        s = dist[:, -1]  # (n,) k-th neighbour distance
        if s.min() <= 0.0:
            raise ValueError("local bandwidth needs distinct points (raise min_dist_km)")
        scale2 = lengthscale_factor**2 * s[:, None] * s[nbr]  # (n, k), symmetric in (i, j)
        w = np.exp(-(dist**2) / scale2).ravel()
    else:
        raise ValueError(f"unknown bandwidth: {bandwidth}")
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    return W.maximum(W.T).tocsr()  # symmetrize: keep edge if either endpoint lists it


def _finish(W: sp.csr_matrix) -> sp.csr_matrix:
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W


def knn_weights(
    pts: np.ndarray, k: int, lengthscale_factor: float, bandwidth: str = "global"
) -> sp.csr_matrix:
    """Symmetrized k-NN adjacency with Gaussian weights on points (n, d) -> (n, n).

    global: w_ij = exp(-|p_i - p_j|^2 / ell^2), ell = factor * median k-NN distance, so
        weights stay O(1) across sizes and units. Suits roughly uniform densities.
    local: self-tuning w_ij = exp(-|p_i - p_j|^2 / (factor^2 s_i s_j)), s_i = distance from i
        to its k-th neighbour (Zelnik-Manor & Perona, NIPS 2004). Needed for clustered real
        layouts, where a global ell makes remote nodes' weights underflow to 0 (isolated nodes
        then tie exactly at the prior score).
    """
    n = pts.shape[0]
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)  # (n, k+1); column 0 is the point itself
    dist, nbr = dist[:, 1:], nbr[:, 1:]  # (n, k)
    if bandwidth == "global":
        ell = lengthscale_factor * np.median(dist)
        w = np.exp(-((dist / ell) ** 2)).ravel()  # same rounding as before the refactor (006)
    elif bandwidth == "local":
        s = dist[:, -1]  # (n,) k-th neighbour distance
        if s.min() <= 0.0:
            raise ValueError("local bandwidth needs distinct points (raise min_dist_km)")
        scale2 = lengthscale_factor**2 * s[:, None] * s[nbr]  # (n, k), symmetric in (i, j)
        w = np.exp(-(dist**2) / scale2).ravel()
    else:
        raise ValueError(f"unknown bandwidth: {bandwidth}")
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    return W.maximum(W.T).tocsr()  # symmetrize: keep edge if either endpoint lists it


def _finish(W: sp.csr_matrix) -> sp.csr_matrix:
    W.setdiag(0.0)
    W.eliminate_zeros()
    return W


def knn_graph(
    n: int, rng: np.random.Generator, k: int, lengthscale_factor: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Symmetrized k-NN graph on uniform points in the unit square."""
    pts = rng.uniform(size=(n, 2))  # (n, 2)
    return _finish(knn_weights(pts, k, lengthscale_factor)), pts


def unit_box(pts: np.ndarray) -> np.ndarray:
    """Shift/scale (n, d) points into [0, 1]^d with the aspect ratio kept."""
    lo = pts.min(axis=0)
    return (pts - lo) / (pts.max(axis=0) - lo).max()


def stations_knn_graph(cfg: dict[str, Any]) -> tuple[sp.csr_matrix, np.ndarray]:
    """k-NN graph on real station coordinates (GHCN-Daily list: one US state, or a country/box).

    Deterministic: the seed changes observations, not the graph. Coordinates returned in
    the unit box (aspect kept) so region targets use the same convention as synthetic graphs.
    """
    from src.data.ghcn import load_station_points

    if cfg.get("weight_jitter") is not None:
        raise ValueError("stations_knn does not support weight_jitter")

    max_nodes = cfg.get("max_nodes")
    pts = load_station_points(
        cfg["path"],
        cfg.get("state"),
        float(cfg.get("min_dist_km", 0.1)),
        cfg.get("id_prefix"),
        cfg.get("box"),
        cfg.get("projection", "equirect"),
        None if max_nodes is None else int(max_nodes),
        int(cfg.get("subsample_seed", 0)),
    )
    bw = cfg.get("bandwidth", "global")
    W = knn_weights(pts, int(cfg["k"]), cfg["lengthscale_factor"], bw)  # km; scale-free
    return _finish(W), unit_box(pts)


def mirror_knn_graph(
    n: int, rng: np.random.Generator, k: int, lengthscale_factor: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """k-NN graph on a point cloud that is exactly symmetric under x -> 1 - x.

    n/2 uniform points in [0, 0.5) x [0, 1) plus their reflections. Floating-point
    rounding can break the reflection at the 1e-16 level (and with it k-NN membership near
    distance ties), so W is averaged with its mirror image, P W P^T, which makes the
    weighted graph bitwise mirror-invariant. The Laplacian's row sums are taken in column
    order, which the mirror permutes, so A itself is mirror-invariant only up to ~1e-15:
    with no observations, all targets and all candidates, every node ties with its mirror
    twin up to rounding (rel. gap < 1e-12), and the tie-break between twins is rounding.
    """
    if n % 2:
        raise ValueError("mirror kNN needs an even n")
    half = rng.uniform(size=(n // 2, 2)) * np.array([0.5, 1.0])  # (n/2, 2)
    pts = np.vstack([half, np.column_stack([1.0 - half[:, 0], half[:, 1]])])  # (n, 2)
    W = knn_weights(pts, k, lengthscale_factor)
    perm = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])  # mirror twin of i
    W = (0.5 * (W + W[perm][:, perm])).tocsr()  # exact: a + b == b + a in IEEE arithmetic
    return _finish(W), pts


def jitter_weights(W: sp.csr_matrix, jitter: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Scale each undirected edge weight by an independent U(1 - j, 1 + j) factor.

    Near-tie knob for graphs whose symmetry makes scores tie exactly at j = 0.
    """
    if not 0.0 <= jitter < 1.0:
        raise ValueError("weight_jitter must be in [0, 1) to keep weights positive")
    U = sp.triu(W, k=1).tocoo()
    f = rng.uniform(1.0 - jitter, 1.0 + jitter, size=U.nnz)
    J = sp.coo_matrix((U.data * f, (U.row, U.col)), shape=W.shape)
    return (J + J.T).tocsr()


def build_graph(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[sp.csr_matrix, np.ndarray]:
    kind = cfg["kind"]
    if kind == "grid":
        # Near-tie knob: weights mid * U(1 - j, 1 + j). On a uniform grid every corner (and
        # every symmetric orbit) ties exactly at j = 0; the top-2 score gap grows ~ linearly in j.
        jitter = cfg.get("weight_jitter")
        if jitter is not None:
            mid, j = float(cfg.get("weight_mid", 1.0)), float(jitter)
            if not 0.0 <= j < 1.0:
                raise ValueError("weight_jitter must be in [0, 1) to keep weights positive")
            low, high = mid * (1.0 - j), mid * (1.0 + j)
        else:
            low, high = cfg["weight_low"], cfg["weight_high"]
        return grid_graph(
            int(cfg["side"]),
            rng,
            low,
            high,
            int(cfg.get("dim", 2)),
            float(cfg.get("h_power", 0.0)),
        )
    if kind == "rewired_grid":
        return rewired_grid_graph(
            int(cfg["side"]),
            rng,
            cfg["weight_low"],
            cfg["weight_high"],
            int(cfg.get("dim", 3)),
            float(cfg.get("rewire_frac", 0.0)),
        )
    if kind == "grid_long":
        return grid_long_graph(
            int(cfg["side"]),
            rng,
            cfg["weight_low"],
            cfg["weight_high"],
            int(cfg.get("dim", 3)),
            float(cfg.get("long_frac", 0.0)),
            float(cfg.get("min_dist_frac", 0.5)),
            float(cfg.get("max_dist_frac", np.inf)),
            int(cfg.get("max_tries_per_edge", 200)),
        )
    if kind in ("knn", "mirror_knn"):
        builder = mirror_knn_graph if kind == "mirror_knn" else knn_graph
        W, coords = builder(int(cfg["n"]), rng, int(cfg["k"]), cfg["lengthscale_factor"])
        jitter = cfg.get("weight_jitter")
        if jitter is not None:
            W = jitter_weights(W, float(jitter), rng)
        return W, coords
    if kind == "stations_knn":
        return stations_knn_graph(cfg)
    raise ValueError(f"unknown graph kind: {kind}")
