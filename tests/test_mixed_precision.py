"""Mixed-precision PCG: float32 inner iterations must not change what gets certified."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.selectors import select_adaptive, select_direct
from src.solvers.pcg import BlockPCG, MixedPCG, WorkCounter, make_pcg
from tests.test_core import ADAPTIVE, RACE, dense_scores, small_problem

MIXED = {**ADAPTIVE, "precision": "mixed"}


def _run_to(solver, A, E: np.ndarray, tol: float, rounds: int = 400) -> np.ndarray:
    cols = np.arange(E.shape[1])
    R = E
    for _ in range(rounds):
        act = cols[~solver.done]
        if act.size == 0:
            break
        solver.step(act, 4)
        _, Rres = solver.true_residual(act, E[:, act])
        solver.after_check(act, Rres)
        R = E - A @ solver.full_iterate()
        if np.linalg.norm(R, axis=0).max() <= tol:
            break
    return R


@pytest.mark.parametrize("precond", [{"kind": "jacobi"}, {"kind": "ssor", "omega": 1.2}])
def test_mixed_refinement_reaches_float64_accuracy(precond):
    prob = small_problem(0, tau=0.05)
    m = 6
    E = np.zeros((prob.n, m))  # (n, m) unit right-hand sides
    E[prob.candidates[:m], np.arange(m)] = 1.0
    work = WorkCounter()
    solver = make_pcg(prob.A, E, {"precond": precond, "precision": "mixed"}, work)
    assert isinstance(solver, MixedPCG)
    R = _run_to(solver, prob.A, E, 1e-11)
    # float32 alone stalls near 1e-6 relative; refinement restarts get far below that.
    assert np.linalg.norm(R, axis=0).max() <= 1e-11
    assert work.restarts > 0 and work.low_matvecs > 0
    assert work.low_matvecs + work.check_matvecs == work.matvecs
    assert solver.inner.X.dtype == np.float32 and solver.base.dtype == np.float64


def test_float64_default_is_plain_block_pcg():
    prob = small_problem(1)
    E = np.eye(prob.n)[:, :3]
    assert isinstance(make_pcg(prob.A, E, {"precond": {"kind": "jacobi"}}, WorkCounter()), BlockPCG)
    with pytest.raises(ValueError):
        make_pcg(prob.A, E, {"precond": {"kind": "jacobi"}, "precision": "half"}, WorkCounter())


@pytest.mark.parametrize("cfg", [MIXED, {**RACE, "precision": "mixed"}], ids=["rr", "race"])
@pytest.mark.parametrize("kind", ["grid", "knn"])
@pytest.mark.parametrize("seed", range(4))
def test_mixed_adaptive_picks_exact_winner(kind, seed, cfg):
    prob = small_problem(seed, kind=kind)
    ref, g = select_direct(prob, {"name": "direct", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    sel = select_adaptive(prob, cfg)
    assert sel.status in {"certified", "eps_certified"}
    chosen_g = g[np.flatnonzero(prob.candidates == sel.chosen)[0]]
    assert g.max() - chosen_g <= 1e-9 * g.max()
    if sel.status == "certified":
        assert sel.chosen == ref.chosen


@pytest.mark.parametrize("seed", range(3))
def test_mixed_final_intervals_contain_exact_scores(seed):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    sel = select_adaptive(prob, {**MIXED, "keep_intervals": True})
    tol = 1e-12 * max(1.0, g.max())
    assert np.all(sel.extra["lo"] <= g + tol) and np.all(g <= sel.extra["hi"] + tol)
    assert sel.work["low_matvecs"] > 0


def test_cols_helper_slices_only_contiguous_runs():
    from src.solvers.pcg import col_index

    assert col_index(np.arange(3, 7)) == slice(3, 7)
    assert col_index(np.array([5])) == slice(5, 6)
    np.testing.assert_array_equal(col_index(np.array([1, 2, 4])), [1, 2, 4])
    np.testing.assert_array_equal(col_index(np.array([0, 2, 1])), [0, 2, 1])
