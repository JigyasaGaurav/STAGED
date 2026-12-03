"""GHCN station parsing, projection, de-duplication and the stations_knn graph."""

from __future__ import annotations

import numpy as np

from src.data.ghcn import dedupe, load_station_points, parse_stations, project_km
from src.graphs.build import build_graph, knn_graph, knn_weights

LINES = [
    "US1MNAA0001  45.0000  -93.0000  250.0 MN A                                      \n",
    "US1MNAA0002  45.0000  -93.0000  250.0 MN A DUPLICATE SITE                       \n",
    "US1MNAA0003  45.1000  -93.0000  250.0 MN B                                      \n",
    "US1MNAA0004  45.0000  -93.1000  250.0 MN C                                      \n",
    "US1WIAA0001  44.0000  -90.0000  250.0 WI D                                      \n",
    "short\n",
]


def test_parse_filters_state_and_reads_columns() -> None:
    ids, ll = parse_stations(LINES, "MN")
    assert ids == ["US1MNAA0001", "US1MNAA0002", "US1MNAA0003", "US1MNAA0004"]
    assert np.allclose(ll[2], [45.1, -93.0])
    assert parse_stations(LINES, None)[1].shape == (5, 2)


def test_projection_distances() -> None:
    _, ll = parse_stations(LINES, "MN")
    p = project_km(ll)
    # 0.1 deg latitude = 11.12 km; 0.1 deg longitude at ~45.03 deg = 7.86 km
    assert np.isclose(np.linalg.norm(p[2] - p[0]), 11.119, rtol=1e-3)
    assert np.isclose(np.linalg.norm(p[3] - p[0]), 11.119 * np.cos(np.radians(45.025)), rtol=1e-3)


def test_dedupe_keeps_first_of_colocated() -> None:
    _, ll = parse_stations(LINES, "MN")
    assert dedupe(project_km(ll), 0.1).tolist() == [0, 2, 3]


def test_stations_graph(tmp_path) -> None:
    rng = np.random.default_rng(0)
    pts = rng.uniform(size=(60, 2)) * [2.0, 1.0] + [44.0, -94.0]
    f = tmp_path / "st.txt"
    rows = [f"US1MNXX{i:04d} {a:8.4f} {b:9.4f} {1.0:6.1f} MN X\n" for i, (a, b) in enumerate(pts)]
    f.write_text("".join(rows))  # GHCN fixed-width layout
    assert load_station_points(f, "MN", 0.1).shape == (60, 2)
    cfg = {"kind": "stations_knn", "path": str(f), "state": "MN", "k": 5, "lengthscale_factor": 1.0}
    W, c = build_graph(cfg, rng)
    assert W.shape == (60, 60) and abs(W - W.T).nnz == 0 and W.diagonal().max() == 0.0
    assert np.isclose(c.min(), 0.0) and np.isclose(c.max(), 1.0)
    W2, _ = build_graph(cfg, np.random.default_rng(99))  # graph does not depend on the seed
    assert abs(W - W2).nnz == 0


def test_knn_weights_scale_free() -> None:
    pts = np.random.default_rng(1).uniform(size=(50, 2))
    assert abs(knn_weights(pts, 6, 1.0) - knn_weights(1000.0 * pts, 6, 1.0)).max() < 1e-12
    W, _ = knn_graph(50, np.random.default_rng(1), 6, 1.0)
    assert np.allclose(W.toarray(), knn_weights(pts, 6, 1.0).toarray())


def test_local_bandwidth_no_isolated_nodes() -> None:
    rng = np.random.default_rng(2)
    pts = np.vstack([rng.normal(size=(80, 2)) * 0.01, [[50.0, 50.0], [52.0, 49.0], [55.0, 53.0]]])
    deg_g = np.asarray(knn_weights(pts, 4, 1.0).sum(1)).ravel()
    W = knn_weights(pts, 4, 1.0, "local")
    deg_l = np.asarray(W.sum(1)).ravel()
    assert deg_g[-3:].max() < 1e-12  # global ell from the dense cluster isolates the far nodes
    assert deg_l.min() > 0.1 and abs(W - W.T).nnz == 0


def _old_knn(pts: np.ndarray, k: int, f: float):
    """Verbatim pre-refactor k-NN weights (feat/knn-ties), for bitwise regression checks."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    n = pts.shape[0]
    dist, nbr = cKDTree(pts).query(pts, k=k + 1)
    dist, nbr = dist[:, 1:], nbr[:, 1:]
    ell = f * np.median(dist)
    w = np.exp(-((dist / ell) ** 2)).ravel()
    rows = np.repeat(np.arange(n), k)
    W = sp.coo_matrix((w, (rows, nbr.ravel())), shape=(n, n)).tocsr()
    return W.maximum(W.T).tocsr()


def test_synthetic_knn_bitwise_unchanged_and_rng() -> None:
    from src.graphs.build import mirror_knn_graph

    for n in (256, 1024):
        r1, r2 = np.random.default_rng(3407), np.random.default_rng(3407)
        W, pts = knn_graph(n, r1, 8, 1.0)
        W0 = _old_knn(r2.uniform(size=(n, 2)), 8, 1.0)
        W0.setdiag(0.0)
        W0.eliminate_zeros()
        assert abs(W - W0).nnz == 0 and np.array_equal(W.data, W0.data)
        assert r1.random() == r2.random()  # same RNG consumption
        r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
        M, _ = mirror_knn_graph(n, r1, 8, 1.0)
        half = r2.uniform(size=(n // 2, 2)) * np.array([0.5, 1.0])
        p = np.vstack([half, np.column_stack([1.0 - half[:, 0], half[:, 1]])])
        M0 = _old_knn(p, 8, 1.0)
        perm = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])
        M0 = (0.5 * (M0 + M0[perm][:, perm])).tocsr()
        M0.setdiag(0.0)
        M0.eliminate_zeros()
        assert abs(M - M0).nnz == 0
        assert r1.random() == r2.random()


def test_local_bandwidth_one_sided_pairs_symmetric_and_guard() -> None:
    import pytest

    # a hub with many close neighbours: hub-leaf pairs are listed by only one endpoint
    rng = np.random.default_rng(4)
    pts = np.vstack([[0.0, 0.0], rng.normal(size=(6, 2)) * 0.1, rng.normal(size=(30, 2)) * 5.0])
    W = knn_weights(pts, 3, 1.0, "local").toarray()
    assert np.array_equal(W, W.T)
    with pytest.raises(ValueError):
        knn_weights(np.vstack([pts] + [pts[:1]] * 3), 3, 1.0, "local")  # k+1 coincident
