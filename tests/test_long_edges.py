"""Grid + long-range edges (idea 049): graph builder invariants and a known fill answer."""

import numpy as np
import scipy.sparse as sp

from src.graphs.build import build_graph, grid_graph
from src.solvers.direct import factorize


def _cfg(**kw):
    return {"kind": "grid_long", "side": 8, "dim": 2, "weight_low": 0.5, "weight_high": 1.5, **kw}


def test_zero_frac_is_plain_grid():
    W0, c0 = grid_graph(8, np.random.default_rng(1), 0.5, 1.5, 2)
    W1, c1 = build_graph(_cfg(long_frac=0.0), np.random.default_rng(1))
    assert (W0 != W1).nnz == 0
    assert np.array_equal(c0, c1)


def test_long_edges_count_distance_symmetry():
    W0, _ = grid_graph(8, np.random.default_rng(2), 0.5, 1.5, 2)
    W, coords = build_graph(_cfg(long_frac=0.25, min_dist_frac=0.5), np.random.default_rng(2))
    assert (W != W.T).nnz == 0 and W.diagonal().max() == 0.0
    extra = sp.triu(W, 1).nnz - sp.triu(W0, 1).nnz
    assert extra == round(0.25 * 64)
    # every new edge spans lattice L1 distance >= 0.5 * side; grid edges keep their weights
    D = sp.triu(W - W0, 1).tocoo()
    lat = coords * 7
    dist = np.abs(lat[D.row] - lat[D.col]).sum(axis=1)
    assert dist.min() >= 4.0 - 1e-9
    assert np.allclose(W0[W0.nonzero()], W[W0.nonzero()])


def test_known_fill_path_vs_cycle():
    """L + I of a 4-node path (natural order) has Cholesky column counts (2,2,2,1): nnz 7,
    flops n + sum(c^2 + 2c) = 13; closing the cycle with one long edge gives (3,3,2,1): 9, 23."""
    path = sp.diags([np.ones(3), np.ones(3)], [-1, 1], shape=(4, 4)).tolil()
    cyc = path.copy()
    cyc[0, 3] = cyc[3, 0] = 1.0
    for W, nnz, flops in ((path, 7, 13.0), (cyc, 9, 23.0)):
        W = sp.csr_matrix(W)
        A = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W + sp.identity(4)).tocsr()
        f = factorize(A, "NATURAL")
        assert f.chol_nnz == nnz
        assert f.chol_factor_flops == flops


def test_cell_values_picks_cheapest_direct_and_ratios():
    from src.analysis.long_edge_summary import cell_values

    base = {"n": 10, "nnz": 50, "solves": 2, "is_best": True}
    recs = [
        {
            **base,
            "method": "direct_mmd",
            "chol_factor_flops": 300.0,
            "chol_nnz": 30,
            "wall_seconds": 0.2,
        },
        {
            **base,
            "method": "metis",
            "chol_factor_flops": 200.0,
            "chol_nnz": 20,
            "wall_seconds": 0.4,
        },
        {**base, "method": "cert", "work_equiv": 4.0, "matvecs": 4, "wall_seconds": 1.0},
    ]
    v = cell_values(recs, ["direct_mmd", "metis"], ["cert"], vec_flops=0.0)
    assert v["best_direct_flops"] == 200.0 and v["best_is_metis"] == 1.0
    assert v["best_direct_cost"] == 200.0 + 2 * (4 * 20 - 2 * 10)  # factor + 2 solve pairs
    assert v["cert.flops"] == 2 * 50 * 4.0
    assert v["cert.iter_over_direct"] == 400.0 / 320.0
    assert v["cert.wall_over_direct"] == 1.0 / 0.2  # min direct wall
    assert v["n_not_best"] == 0.0


def test_distance_band_and_unbounded_default():
    """max_dist_frac bounds every new edge's L1 length; an infinite band reproduces 049's draw."""
    W_def, _ = build_graph(_cfg(side=16, long_frac=0.1), np.random.default_rng(5))
    W_inf, _ = build_graph(
        _cfg(side=16, long_frac=0.1, max_dist_frac=float("inf")), np.random.default_rng(5)
    )
    assert (W_def != W_inf).nnz == 0
    W0, _ = grid_graph(16, np.random.default_rng(6), 0.5, 1.5, 2)
    W, coords = build_graph(
        _cfg(side=16, long_frac=0.1, min_dist_frac=0.25, max_dist_frac=0.5, max_tries_per_edge=999),
        np.random.default_rng(6),
    )
    D = sp.triu(W - W0, 1).tocoo()
    dist = np.abs(coords[D.row] * 15 - coords[D.col] * 15).sum(axis=1)
    assert D.nnz == round(0.1 * 256)
    assert dist.min() >= 4.0 - 1e-9 and dist.max() <= 8.0 + 1e-9
