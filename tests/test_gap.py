"""Near-tie benchmark pieces: jitter knob, symmetric ties, spectrum, and the gap fits."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.bounds import exact_scores
from src.analysis.gap import analyze, bound_iters_per_decade, gap_bin, linear_fit
from src.gp.model import build_problem
from src.graphs.build import build_graph
from src.solvers.spectrum import cg_rate, condition_numbers


def _cfg(side: int, jitter: float) -> dict:
    return {
        "graph": {"kind": "grid", "side": side, "weight_mid": 1.0, "weight_jitter": jitter,
                  "weight_low": 0.5, "weight_high": 1.5},
        "gp": {"tau": 1.0, "sigma2": 0.5, "n_observed": 0},
        "pool": {"kind": "all"},
        "targets": {"kind": "all"},
    }  # fmt: skip


def _scores(side: int, jitter: float, seed: int = 0) -> np.ndarray:
    prob = build_problem(_cfg(side, jitter), np.random.default_rng(seed))
    C = np.linalg.inv(prob.A.toarray())  # (n, n)
    return exact_scores(C[:, prob.candidates], prob.candidates, prob.targets, prob.sigma2)


def test_jitter_overrides_weight_range() -> None:
    W, _ = build_graph(_cfg(6, 0.0)["graph"], np.random.default_rng(0))
    assert np.allclose(W.data, 1.0)
    W, _ = build_graph(_cfg(6, 0.2)["graph"], np.random.default_rng(0))
    assert W.data.min() >= 0.8 and W.data.max() <= 1.2
    with pytest.raises(ValueError):
        build_graph(_cfg(6, 1.0)["graph"], np.random.default_rng(0))


def test_zero_jitter_gives_symmetric_tie_and_gap_grows_with_jitter() -> None:
    gaps = []
    for j in (0.0, 1e-6, 1e-3):
        g = np.sort(_scores(8, j))[::-1]
        gaps.append((g[0] - g[1]) / g[0])
    assert gaps[0] < 1e-12
    assert 1e-9 < gaps[1] < gaps[2]
    assert gaps[2] / gaps[1] == pytest.approx(1e3, rel=0.2)  # linear in the jitter


def test_condition_numbers_match_dense() -> None:
    prob = build_problem(_cfg(5, 0.3), np.random.default_rng(1))
    A = prob.A.toarray()
    ev = np.linalg.eigvalsh(A)
    d = 1 / np.sqrt(np.diag(A))
    evj = np.linalg.eigvalsh(d[:, None] * A * d[None, :])
    k = condition_numbers(sp.csr_matrix(A))
    assert k["kappa_none"] == pytest.approx(ev[-1] / ev[0])
    assert k["kappa_jacobi"] == pytest.approx(evj[-1] / evj[0])


def test_cg_rate_and_bound() -> None:
    assert cg_rate(1.0) == 0.0
    assert cg_rate(9.0) == pytest.approx(0.5)
    assert bound_iters_per_decade(9.0) == pytest.approx(math.log(10) / math.log(2))


def test_linear_fit_and_bins() -> None:
    x = np.arange(6.0)
    f = linear_fit(x, 3.0 + 2.0 * x)
    assert f["slope"] == pytest.approx(2.0) and f["intercept"] == pytest.approx(3.0)
    assert f["r2"] == pytest.approx(1.0)
    assert gap_bin(1e-14, 1e-12) == "tie"
    assert gap_bin(3e-5, 1e-12) == "1e-5"


def test_analyze_recovers_slope_per_group() -> None:
    run_cfg = {
        "sweep": {"graph.weight_jitter": [0], "gp.tau": [1.0, 0.1]},
        "methods": [{"name": "ad", "type": "adaptive", "precond": {"kind": "jacobi"}}],
    }
    recs = []
    # Seeds are the bootstrap clusters; noiseless data, so every resample gives the same slope.
    for tau, slope in ((1.0, 4.0), (0.1, 10.0)):
        for seed, gap in zip((1, 1, 2, 2, 3), (1e-2, 1e-4, 1e-6, 1e-8, 1e-14), strict=True):
            recs.append({
                "method": "ad", "gp.tau": tau, "seed": seed, "true_rel_gap": gap, "is_best": True,
                "status": "certified" if gap > 1e-12 else "eps_certified",
                "work_equiv": 100 * slope * -math.log10(gap), "rel_regret": 0.0,
                "iters_max": 5 + slope * -math.log10(gap), "kappa_jacobi": 9.0,
            })  # fmt: skip
    cfg = {"gap_key": "graph.weight_jitter", "fit_range": [1e-9, 1e-1], "n_boot": 50}
    res = analyze(recs, run_cfg, cfg)
    slopes = {f["gp.tau"]: f["iters_max"]["slope"] for f in res["fits"]}
    assert slopes[1.0] == pytest.approx(4.0) and slopes[0.1] == pytest.approx(10.0)
    for f in res["fits"]:
        lo, hi = f["iters_max"]["slope_ci95"]
        assert lo == pytest.approx(f["iters_max"]["slope"]) == hi
    assert all(f["iters_max"]["n"] == 4 for f in res["fits"])  # tie excluded from fits
    assert {t["gap_bin"] for t in res["table"]} >= {"tie", "1e-2", "1e-8"}
    assert all(t["opt_rate"] == 1.0 for t in res["table"])  # zero regret counts at ties too
