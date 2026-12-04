"""Grid weight scaling h^-p (refinement-inspired family): exact scaling, same rng stream."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.graphs.build import build_graph


def _grid(h_power: float, side: int = 5) -> sp.csr_matrix:
    cfg = {"kind": "grid", "side": side, "weight_low": 0.5, "weight_high": 1.5, "dim": 3}
    if h_power:
        cfg["h_power"] = h_power
    W, _ = build_graph(cfg, np.random.default_rng(3407))
    return W


def test_h_power_scales_weights_by_h_minus_p():
    W0, W2 = _grid(0.0), _grid(2.0)
    assert abs(W2 - 16.0 * W0).max() < 1e-12  # side 5: h = 1/4, h^-2 = 16
    assert (W0.indices == W2.indices).all()


def test_h_power_does_not_change_rng_consumption():
    rng0, rng2 = np.random.default_rng(1), np.random.default_rng(1)
    base = {"kind": "grid", "side": 4, "weight_low": 0.5, "weight_high": 1.5, "dim": 2}
    build_graph(base, rng0)
    build_graph({**base, "h_power": 2.0}, rng2)
    assert rng0.uniform() == rng2.uniform()


def test_amg_preconditioner_is_symmetric_and_accelerates_cg():
    from src.solvers.pcg import BlockPCG, WorkCounter
    from src.solvers.preconditioners import build_preconditioner

    W = _grid(2.0, side=10)
    A = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W + sp.eye(W.shape[0])).tocsr()
    M = build_preconditioner({"kind": "amg"}, A)
    R = np.random.default_rng(0).standard_normal((A.shape[0], 2))
    Z = M.apply(R)
    assert abs(R[:, 0] @ Z[:, 1] - R[:, 1] @ Z[:, 0]) < 1e-10 * np.abs(Z).max()
    iters = {}
    for kind in ("jacobi", "amg"):
        s = BlockPCG(A, R, build_preconditioner({"kind": kind}, A), WorkCounter())
        while np.linalg.norm(s.R, axis=0).max() > 1e-8 and s.iters.max() < 2000:
            s.step(np.arange(2))
        iters[kind] = s.iters.max()
    assert iters["amg"] * 3 < iters["jacobi"]
