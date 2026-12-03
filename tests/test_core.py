"""Correctness checks: rank-one formula, analytic path gains, PCG, interval containment,
and that certified selection agrees with the exact winner."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.bounds import exact_scores, score_intervals
from src.acquisition.selectors import (
    select_adaptive,
    select_direct,
    select_fixed_budget,
    select_uniform,
)
from src.gp.model import GraphGPProblem, build_problem, laplacian
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import SSOR, Jacobi

JAC = {"kind": "jacobi"}


def path_problem() -> GraphGPProblem:
    W = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float))
    A = (laplacian(W) + sp.identity(3)).tocsr()
    return GraphGPProblem(A, np.arange(3), np.arange(3), sigma2=1.0, lam_floor=1.0)


def small_problem(seed: int, kind: str = "grid", tau: float = 0.2) -> GraphGPProblem:
    graph = (
        {"kind": "grid", "side": 8, "weight_low": 0.5, "weight_high": 1.5}
        if kind == "grid"
        else {"kind": "knn", "n": 64, "k": 5, "lengthscale_factor": 1.0}
    )
    cfg = {
        "graph": graph,
        "gp": {"tau": tau, "sigma2": 0.5, "n_observed": 4},
        "pool": {"kind": "all"},
        "targets": {"kind": "region", "center": [0.3, 0.3], "radius": 0.4},
    }
    return build_problem(cfg, np.random.default_rng(seed))


def dense_scores(prob: GraphGPProblem) -> np.ndarray:
    C = np.linalg.inv(prob.A.toarray())
    return exact_scores(C[:, prob.candidates], prob.candidates, prob.targets, prob.sigma2)


def test_path_analytic_gains():
    g = dense_scores(path_problem())
    np.testing.assert_allclose(g, [15 / 52, 1 / 4, 15 / 52], rtol=0, atol=1e-14)


@pytest.mark.parametrize("seed", [0, 1])
def test_rank_one_update_matches_trace_reduction(seed):
    prob = small_problem(seed)
    C = np.linalg.inv(prob.A.toarray())
    g = dense_scores(prob)
    T = prob.targets
    for k, i in enumerate(prob.candidates[:10]):
        C_new = np.linalg.inv(prob.observe(int(i)).A.toarray())
        reduction = np.trace(C[np.ix_(T, T)]) - np.trace(C_new[np.ix_(T, T)])
        assert reduction == pytest.approx(g[k], rel=1e-10)


@pytest.mark.parametrize("precond", ["jacobi", "ssor"])
def test_block_pcg_converges(precond):
    prob = small_problem(3)
    M = Jacobi(prob.A) if precond == "jacobi" else SSOR(prob.A, 1.2)
    E = np.eye(prob.n)[:, prob.candidates]
    s = BlockPCG(prob.A, E, M, WorkCounter())
    s.step(np.arange(prob.candidates.size), 200)
    np.testing.assert_allclose(s.X, np.linalg.solve(prob.A.toarray(), E), atol=1e-9)


@pytest.mark.parametrize("diag_bound", ["quadratic", "radius"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_intervals_contain_exact_scores_every_iteration(seed, diag_bound):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    cand = prob.candidates
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, Jacobi(prob.A), WorkCounter())
    cols = np.arange(cand.size)
    for _ in range(60):
        s.step(cols, 1)
        AX, R = s.true_residual(cols, E)
        lo, hi = score_intervals(
            s.X, AX, R, cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor,
            diag_bound,
        )  # fmt: skip
        tol = 1e-12 * max(1.0, g.max())
        assert np.all(lo <= g + tol) and np.all(g <= hi + tol)


ADAPTIVE = {
    "name": "adaptive", "chunk": 3, "max_iters": 500, "eps_abs": 0.0, "eps_rel": 1e-9,
    "precond": JAC,
}  # fmt: skip


RACE = {**ADAPTIVE, "allocation": "race", "race_width": 1, "warmup_chunks": 1}


@pytest.mark.parametrize(
    "cfg", [ADAPTIVE, RACE, {**RACE, "race_width": 3}], ids=["rr", "race1", "race3"]
)
@pytest.mark.parametrize("kind", ["grid", "knn"])
@pytest.mark.parametrize("seed", range(4))
def test_adaptive_picks_exact_winner(kind, seed, cfg):
    prob = small_problem(seed, kind=kind)
    ref, g = select_direct(prob, {"name": "direct", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    sel = select_adaptive(prob, cfg)
    assert sel.status in {"certified", "eps_certified"}
    chosen_g = g[np.flatnonzero(prob.candidates == sel.chosen)[0]]
    assert g.max() - chosen_g <= 1e-9 * g.max()
    if sel.status == "certified":
        assert sel.chosen == ref.chosen


def test_exact_tie_needs_eps_rule():
    prob = path_problem()  # nodes 0 and 2 tie exactly
    strict = select_adaptive(prob, {**ADAPTIVE, "eps_rel": 0.0, "max_iters": 30})
    assert strict.status == "cap_unresolved"
    loose = select_adaptive(prob, ADAPTIVE)
    assert loose.status == "eps_certified" and loose.chosen in (0, 2)


@pytest.mark.parametrize("seed", range(3))
def test_race_with_full_width_equals_round_robin(seed):
    prob = small_problem(seed, kind="knn", tau=0.05)
    rr = select_adaptive(prob, ADAPTIVE)
    wide = select_adaptive(prob, {**RACE, "race_width": prob.candidates.size})
    assert wide.chosen == rr.chosen and wide.status == rr.status
    assert wide.work == rr.work


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("seed", range(3))
def test_race_final_intervals_contain_exact_scores(seed, width):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    for cfg in (ADAPTIVE, {**RACE, "race_width": width}):
        sel = select_adaptive(prob, {**cfg, "keep_intervals": True})
        tol = 1e-12 * max(1.0, g.max())
        assert np.all(sel.extra["lo"] <= g + tol) and np.all(g <= sel.extra["hi"] + tol)


def test_race_columns_rules():
    from src.acquisition.selectors import _race_columns

    lo = np.array([0.5, 0.9, 0.1, 0.2, 0.3])
    hi = np.array([1.0, 1.2, 2.0, 0.4, 1.5])
    active = np.ones(5, dtype=bool)
    elig = active.copy()
    # leader 1 (max lo), then challengers by largest hi, leader excluded from challengers
    np.testing.assert_array_equal(_race_columns(elig, active, lo, hi, 2), [1, 2, 4])
    # leader not eligible: its slot goes to the next challenger; ineligible never returned
    elig[1] = elig[2] = False
    np.testing.assert_array_equal(_race_columns(elig, active, lo, hi, 1), [4, 0])


def test_race_saves_work_on_fixed_instance():
    prob = small_problem(0, kind="grid", tau=0.05)
    rr = select_adaptive(prob, ADAPTIVE)
    race = select_adaptive(prob, {**RACE, "race_width": 4})
    assert race.chosen == rr.chosen
    assert race.work["matvecs"] < rr.work["matvecs"]


def test_race_warmup_zero_and_tiny_cap_run():
    prob = small_problem(1)
    s0 = select_adaptive(prob, {**RACE, "warmup_chunks": 0})
    assert s0.status in {"certified", "eps_certified"}
    s1 = select_adaptive(prob, {**RACE, "max_iters": 1})
    assert s1.status == "cap_unresolved" and s1.extra["iters_max"] <= ADAPTIVE["chunk"]


def test_race_exact_tie_needs_eps_rule():
    prob = path_problem()
    strict = select_adaptive(prob, {**RACE, "eps_rel": 0.0, "max_iters": 30})
    assert strict.status == "cap_unresolved"
    loose = select_adaptive(prob, RACE)
    assert loose.status == "eps_certified" and loose.chosen in (0, 2)


@pytest.mark.parametrize(
    "bad", [{"allocation": "bogus"}, {"race_width": 0}, {"max_iters": 0}, {"warmup_chunks": -1}]
)
def test_bad_adaptive_knobs_rejected(bad):
    with pytest.raises(ValueError):
        select_adaptive(path_problem(), {**RACE, **bad})


def test_uniform_and_fixed_budget_run():
    prob = small_problem(5)
    _, g = select_direct(prob, {"name": "direct", "ordering": "NATURAL", "batch": 16})
    u = select_uniform(prob, {"name": "u", "tol": 1e-8, "max_iters": 500, "precond": JAC})
    assert u.status == "converged"
    assert g[np.flatnonzero(prob.candidates == u.chosen)[0]] == pytest.approx(g.max(), rel=1e-6)
    f = select_fixed_budget(prob, {"name": "f", "iters": 5, "precond": JAC})
    assert f.work["matvecs"] == 5 * prob.candidates.size
