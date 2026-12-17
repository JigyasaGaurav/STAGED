"""Mirror-symmetric kNN near-ties, edge-weight jitter, own-path greedy and its analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.bounds import exact_scores
from src.analysis.paths import analyze, dedupe
from src.experiments.acquire import own_paths
from src.gp.model import build_problem
from src.graphs.build import build_graph, jitter_weights, knn_graph

DIRECT = {"name": "direct_lu", "ordering": "MMD_AT_PLUS_A", "batch": 64}


def _cfg(n: int, jitter: float | None, kind: str = "mirror_knn") -> dict:
    graph = {"kind": kind, "n": n, "k": 6, "lengthscale_factor": 1.0}
    if jitter is not None:
        graph["weight_jitter"] = jitter
    return {"graph": graph, "gp": {"tau": 0.5, "sigma2": 0.5, "n_observed": 0},
            "pool": {"kind": "all"}, "targets": {"kind": "all"}}  # fmt: skip


def _scores(cfg: dict, seed: int = 0) -> np.ndarray:
    prob = build_problem(cfg, np.random.default_rng(seed))
    C = np.linalg.inv(prob.A.toarray())  # (n, n)
    return exact_scores(C[:, prob.candidates], prob.candidates, prob.targets, prob.sigma2)


def test_mirror_graph_is_exactly_symmetric() -> None:
    n = 64
    W, pts = build_graph(_cfg(n, None)["graph"], np.random.default_rng(1))
    perm = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])
    assert np.allclose(pts[perm, 0], 1.0 - pts[:, 0]) and np.allclose(pts[perm, 1], pts[:, 1])
    assert (W != W[perm][:, perm]).nnz == 0  # bitwise mirror-invariant
    assert (W != W.T).nnz == 0 and W.diagonal().max() == 0.0


def test_mirror_twins_tie_and_jitter_opens_gap() -> None:
    n = 64
    g0 = _scores(_cfg(n, 0.0))
    assert np.allclose(g0[: n // 2], g0[n // 2 :], rtol=1e-12, atol=0)  # every twin pair ties
    top = np.sort(g0)[::-1]
    assert (top[0] - top[1]) / top[0] < 1e-12
    gaps = []
    for j in (1e-4, 1e-2):
        gs = np.sort(_scores(_cfg(n, j)))[::-1]
        gaps.append((gs[0] - gs[1]) / gs[0])
    assert 0 < gaps[0] < gaps[1]


def test_jitter_weights_bounds_and_zero_is_identity() -> None:
    W, _ = knn_graph(50, np.random.default_rng(2), 5, 1.0)
    J = jitter_weights(W, 0.1, np.random.default_rng(3))
    ratio = J[W.nonzero()].A1 / W[W.nonzero()].A1
    assert ratio.min() >= 0.9 and ratio.max() <= 1.1 and (J != J.T).nnz == 0
    assert (J.nonzero()[0] == W.nonzero()[0]).all()
    assert abs(jitter_weights(W, 0.0, np.random.default_rng(3)) - W).max() == 0.0
    with pytest.raises(ValueError):
        jitter_weights(W, 1.0, np.random.default_rng(3))


def test_own_paths_exact_for_direct_and_certified() -> None:
    """The exact method and a certified selector reproduce the greedy path value."""
    prob = build_problem(_cfg(48, 0.05), np.random.default_rng(5))
    from src.acquisition.selectors import select_direct

    ref_vals, p = [], prob
    for _ in range(3):
        sel, g = select_direct(p, DIRECT)
        ref_vals.append(float(g.max()))
        p = p.observe(sel.chosen)
    cfg = {"direct": DIRECT, "methods": [
        {**DIRECT, "type": "direct"},
        {"name": "adaptive", "type": "adaptive", "chunk": 4, "max_iters": 2000, "eps_abs": 0.0,
         "eps_rel": 1e-9, "precond": {"kind": "jacobi"}},
        {"name": "fixed_1", "type": "fixed_budget", "iters": 1, "precond": {"kind": "jacobi"}},
    ]}  # fmt: skip
    recs = own_paths(prob, cfg, 3, {"point": 0, "seed": 5}, ref_vals)
    by = {r["method"]: r for r in recs}
    for m in ("direct_lu", "adaptive"):
        assert np.max(np.abs(by[m]["rel_path_regret"])) < 1e-10
    assert len(by["fixed_1"]["picks"]) == 3 and len(set(by["fixed_1"]["picks"])) == 3
    rows = analyze(dedupe(recs + recs), [], 1e-9)
    assert {r["method"]: r["n"] for r in rows} == {"direct_lu": 1, "adaptive": 1, "fixed_1": 1}
    assert {r["method"]: r["exact_path_rate"] for r in rows}["adaptive"] == 1.0
