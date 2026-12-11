"""Rewired periodic grid (idea 027): torus structure, degree/weight preservation, ball volumes."""

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.geometry import gershgorin_upper
from src.acquisition.patch import graph_balls
from src.graphs.build import double_edge_swaps, periodic_grid_edges, rewired_grid_graph


def _degrees(W: sp.csr_matrix) -> np.ndarray:
    return np.diff(W.tocsr().indptr)


def test_torus_is_six_regular_and_octahedral_balls():
    W, coords = rewired_grid_graph(8, np.random.default_rng(0), 0.5, 1.5, dim=3, rewire_frac=0.0)
    assert W.shape == (512, 512) and coords.shape == (512, 3)
    assert (_degrees(W) == 6).all()
    assert abs(W - W.T).max() == 0 and W.diagonal().max() == 0
    A = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W + sp.eye(512)).tocsr()
    cand = np.array([0, 100, 511])
    sizes = np.diff(graph_balls(A, cand, 2).indptr)
    # 3D lattice ball |x|+|y|+|z| <= r has (2r+1)(2r^2+2r+3)/3 points: r=2 -> 25 (r < side/2).
    assert (sizes == 25).all()
    assert (np.diff(graph_balls(A, cand, 3).indptr) == 63).all()


def test_swaps_preserve_degree_and_weights():
    rng = np.random.default_rng(1)
    W0, _ = rewired_grid_graph(6, np.random.default_rng(2), 0.5, 1.5, rewire_frac=0.0)
    W1, _ = rewired_grid_graph(6, np.random.default_rng(2), 0.5, 1.5, rewire_frac=1.0)
    assert (_degrees(W1) == 6).all()
    assert W1.diagonal().max() == 0 and abs(W1 - W1.T).max() == 0
    # same weight multiset (each undirected edge appears twice in W)
    np.testing.assert_allclose(np.sort(W0.data), np.sort(W1.data))
    # most edges actually moved
    E0 = set(zip(*sp.triu(W0).nonzero(), strict=True))
    E1 = set(zip(*sp.triu(W1).nonzero(), strict=True))
    assert len(E0 & E1) < 0.5 * len(E0)
    u, v = periodic_grid_edges(4, 3)
    u2, v2, done = double_edge_swaps(u, v, 10, rng, max_tries=1000)
    assert done == 10
    assert np.array_equal(np.bincount(np.r_[u, v]), np.bincount(np.r_[u2, v2]))


def test_rewiring_grows_balls_and_gershgorin():
    side = 10
    W0, _ = rewired_grid_graph(side, np.random.default_rng(3), 1.0, 1.0, rewire_frac=0.0)
    W1, _ = rewired_grid_graph(side, np.random.default_rng(3), 1.0, 1.0, rewire_frac=1.0)
    cand = np.arange(0, side**3, 97)
    s0 = np.diff(graph_balls(W0 + sp.eye(side**3), cand, 3).indptr).mean()
    s1 = np.diff(graph_balls(W1 + sp.eye(side**3), cand, 3).indptr).mean()
    assert s0 == 63 and s1 > 1.5 * s0  # random 6-regular: up to 1 + 6 + 30 + 150 = 187
    # unit weights: L + I has Gershgorin bound 1 + 2*6 = 13 for every rewiring
    for W in (W0, W1):
        A = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W + sp.eye(side**3)).tocsr()
        assert gershgorin_upper(A) == pytest.approx(13.0)


def test_small_side_rejected():
    with pytest.raises(ValueError):
        periodic_grid_edges(2, 3)


def test_geometry_summary_pairs_ratios_per_seed():
    from src.analysis.geometry_summary import collect

    recs = []
    for seed, (wa, wb) in {1: (1.0, 2.0), 2: (4.0, 2.0)}.items():
        recs += [
            {"graph.rewire_frac": 0.0, "seed": seed, "method": "a", "wall_seconds": wa,
             "is_best": True},
            {"graph.rewire_frac": 0.0, "seed": seed, "method": "b", "wall_seconds": wb,
             "is_best": True},
            {"graph.rewire_frac": 0.0, "seed": seed, "method": "geometry", "lam_min": 1.0},
        ]  # fmt: skip
    s = collect(recs, "graph.rewire_frac", "a")[0.0]
    # paired: mean(2/1, 2/4) = 1.25, not mean(b)/mean(a) = 0.8
    assert s["b.wall_ratio"][0] == pytest.approx(1.25)
    assert s["n_seeds"] == 2


def test_laplacian_spectrum_recovers_L():
    from src.acquisition.geometry import laplacian_spectrum

    W, _ = rewired_grid_graph(4, np.random.default_rng(0), 1.0, 1.0, rewire_frac=0.0)
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    obs = np.array([3, 7])
    A = (L + sp.diags(0.1 + np.isin(np.arange(64), obs) / 0.5)).tocsr()
    out = laplacian_spectrum(A, 0.1, obs, 0.5, [1.0])
    # unit-weight 4x4x4 torus: eigenvalues sum_ax 2 - 2 cos(2 pi k / 4) -> lam_2 = 2
    assert out["lap_lam1"] == pytest.approx(0.0, abs=1e-10)
    assert out["lap_lam2"] == pytest.approx(2.0)
    assert out["lap_count_below_1"] == 1
