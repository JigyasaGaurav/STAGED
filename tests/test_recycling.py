"""Recycling across greedy steps: exact residual update, Woodbury columns, and that the
recycled certified selector still returns the exact winner at every step."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.recycling import (
    RecycledAdaptive,
    RecycledUniform,
    WoodburyDirect,
    sm_recycle,
)
from src.acquisition.selectors import eliminate, select_adaptive, select_direct
from src.solvers.pcg import WorkCounter
from tests.test_core import JAC, dense_scores, small_problem

ADAPT = {"name": "a", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 1e-9,
         "precond": JAC}  # fmt: skip
DIRECT = {"name": "d", "ordering": "MMD_AT_PLUS_A", "batch": 64}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sm_recycle_residual_is_exact_for_inexact_iterates(seed):
    prob = small_problem(seed)
    rng = np.random.default_rng(seed)
    cand = prob.candidates
    n, m = prob.n, cand.size
    E = np.zeros((n, m))
    E[cand, np.arange(m)] = 1.0
    S = np.linalg.solve(prob.A.toarray(), E)
    X = S + 1e-2 * rng.standard_normal((n, m))  # deliberately inexact iterates
    R = E - prob.A @ X
    jb = 3
    b = int(cand[jb])
    Xn, Rn = sm_recycle(X, R, jb, b, prob.sigma2)
    new = prob.observe(b)
    En = np.delete(E, jb, axis=1)
    np.testing.assert_allclose(Rn, En - new.A @ Xn, atol=1e-12)
    # With exact columns the update is Sherman-Morrison: the new exact inverse columns.
    Sn, _ = sm_recycle(S, None, jb, b, prob.sigma2)
    np.testing.assert_allclose(Sn, np.linalg.solve(new.A.toarray(), En), atol=1e-10)


@pytest.mark.parametrize("kind", ["grid", "knn"])
def test_recycled_methods_track_exact_winner_over_steps(kind):
    prob = small_problem(5, kind)
    rec, uni, wb = RecycledAdaptive(), RecycledUniform(), WoodburyDirect()
    ucfg = {"name": "u", "tol": 1e-10, "max_iters": 2000, "precond": JAC, "chunk": 2,
            "winner_tol": 1e-10}  # fmt: skip
    rcfg = {**ADAPT, "winner_tol": 1e-10}
    warm_steps = 0
    for step in range(6):
        g = dense_scores(prob)
        best = int(prob.candidates[np.argmax(g)])
        s_rec = rec(prob, rcfg)
        assert s_rec.status == "certified" and s_rec.chosen == best, step
        warm_steps += int(s_rec.extra["warm"])
        assert uni(prob, ucfg).chosen == best
        s_wb = wb(prob, DIRECT)
        assert s_wb.chosen == best and s_wb.extra["refactored"] == (step == 0)
        assert select_direct(prob, DIRECT)[0].chosen == best
        prob = prob.observe(best)
    assert warm_steps == 5


def test_recycling_saves_work_and_closed_form_matches():
    prob = small_problem(7, "grid", tau=0.05)
    rec, cf = RecycledAdaptive(), RecycledAdaptive()
    rcfg = {**ADAPT, "winner_tol": 1e-10}
    w_cold = w_rec = 0.0
    for _ in range(5):
        s_cold = select_adaptive(prob, ADAPT)
        s_rec = rec(prob, rcfg)
        s_cf = cf(prob, {**rcfg, "residual": "closed_form"})
        assert s_cold.chosen == s_rec.chosen == s_cf.chosen
        w_cold += s_cold.work["work_equiv"]
        w_rec += s_rec.work["work_equiv"]
        prob = prob.observe(s_cold.chosen)
    assert w_rec < w_cold


def test_mismatched_state_starts_cold():
    prob = small_problem(3)
    rec = RecycledAdaptive()
    rec(prob, ADAPT)
    # Observing a node outside the candidate history: nothing to recycle.
    other = small_problem(4)
    s = rec(other.observe(int(other.candidates[0])), ADAPT)
    assert not s.extra["warm"] and s.extra["cold_reason"] == "state mismatch"


def test_recycled_race_tracks_exact_winner_and_labels_certificate():
    prob = small_problem(6, "knn", tau=0.05)
    race, cf = RecycledAdaptive(), RecycledAdaptive()
    rcfg = {**ADAPT, "allocation": "race", "race_width": 2, "winner_tol": 1e-10}
    for _ in range(5):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s = race(prob, rcfg)
        assert s.status == "certified" and s.chosen == best
        assert s.extra["certificate"] == "verified"
        s_cf = cf(prob, {**ADAPT, "residual": "closed_form"})
        assert s_cf.extra["certificate"] == ("unverified" if s_cf.extra["warm"] else "verified")
        prob = prob.observe(best)


def test_eliminate_warm_zero_start_matches_cold():
    prob = small_problem(2)
    m = prob.candidates.size
    E = np.zeros((prob.n, m))
    E[prob.candidates, np.arange(m)] = 1.0
    w_cold, w_warm = WorkCounter(), WorkCounter()
    cold = eliminate(prob, ADAPT, w_cold)
    warm = eliminate(prob, ADAPT, w_warm, np.zeros_like(E), E)
    assert cold.best == warm.best and cold.status == warm.status
    assert w_cold.as_dict() == w_warm.as_dict()
    np.testing.assert_allclose(cold.X, warm.X)


def test_unsafe_denominator_starts_cold():
    prob = small_problem(3)
    rec = RecycledAdaptive()
    cfg = {**ADAPT, "min_den_fraction": 1e6}  # impossible to satisfy
    best = rec(prob, cfg).chosen
    s = rec(prob.observe(best), cfg)
    assert not s.extra["warm"] and s.extra["cold_reason"].startswith("unsafe SM denominator")


def test_woodbury_nd_on_3d_grid_tracks_exact_winner():
    """3D grid + nested-dissection Woodbury: exact picks, factor once, Cholesky flops on step 0."""
    from src.gp.model import build_problem

    cfg = {
        "graph": {"kind": "grid", "dim": 3, "side": 5, "weight_low": 0.5, "weight_high": 1.5},
        "gp": {"tau": 0.2, "sigma2": 0.5, "n_observed": 4},
        "pool": {"kind": "all"},
        "targets": {"kind": "all"},
    }
    prob = build_problem(cfg, np.random.default_rng(3))
    nd = {"name": "w", "ordering": "ND_GRID", "nd_leaf": 2, "batch": 64}
    wb, rec = WoodburyDirect(), RecycledAdaptive()
    for step in range(4):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s = wb(prob, nd)
        assert s.chosen == best and s.extra["refactored"] == (step == 0)
        assert (s.extra["chol_factor_flops"] > 0) == (step == 0)
        if step > 0:  # warm step: only the rank-1 column update, 2 n m flops
            assert s.extra["chol_flops"] == 2.0 * prob.n * prob.candidates.size
        assert select_direct(prob, nd)[0].chosen == best
        s_rec = rec(prob, {**ADAPT, "winner_tol": 1e-10})
        assert s_rec.status == "certified" and s_rec.chosen == best
        prob = prob.observe(best)


def test_nd_grid_rejects_non_grid_coords():
    prob = small_problem(1, "knn")
    with pytest.raises(ValueError):
        WoodburyDirect()(prob, {"name": "w", "ordering": "ND_GRID", "batch": 64})


@pytest.mark.parametrize(
    "targets", [{"kind": "all"}, {"kind": "region", "center": [0.5, 0.5, 0.5], "radius": 0.3}]
)
def test_woodbury_compressed_matches_full_woodbury(targets):
    """Compressed (m, m) state gives the same scores and picks as full columns over many steps."""
    from src.acquisition.recycling import WoodburyCompressed, sm_gram_update
    from src.gp.model import build_problem

    cfg = {
        "graph": {"kind": "grid", "dim": 3, "side": 6, "weight_low": 0.5, "weight_high": 1.5},
        "gp": {"tau": 0.1, "sigma2": 0.5, "n_observed": 4},
        "pool": {"kind": "random", "size": 40},
        "targets": targets,
    }
    prob = build_problem(cfg, np.random.default_rng(5))
    nd = {"name": "w", "ordering": "ND_GRID", "nd_leaf": 2, "batch": 16}
    full, comp = WoodburyDirect(), WoodburyCompressed()
    for step in range(20):
        sf, sc = full(prob, nd), comp(prob, nd)
        np.testing.assert_allclose(comp.last_scores, full.last_scores, rtol=1e-10)
        np.testing.assert_allclose(comp.last_scores, dense_scores(prob), rtol=1e-8)
        assert sc.chosen == sf.chosen and sc.extra["refactored"] == (step == 0)
        if step > 0:
            m = prob.candidates.size
            assert sc.extra["chol_flops"] == 8.0 * m * m
            assert sc.peak_state_bytes - comp.factor_nnz * 12 == 2 * m * m * 8
        prob = prob.observe(sf.chosen)

    # known answer for the Gram update: 2 x 2 identity-like state, sigma2 = 1
    G, Sc = np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([[1.0, 0.5], [0.5, 2.0]])
    Gn, Scn = sm_gram_update(G, Sc, 0, 1.0)  # gamma = 0.5 / 2 = 0.25
    np.testing.assert_allclose(Scn, [[2.0 - 0.5 * 0.25]])
    np.testing.assert_allclose(Gn, [[3.0 - 2 * 1.0 * 0.25 + 2.0 * 0.25**2]])


AMG_FROZEN = {"kind": "amg", "max_coarse": 10, "freeze": True}


def test_frozen_amg_builds_once_and_tracks_exact_winner():
    prob = small_problem(11, "grid", tau=0.1)
    rec, uni = RecycledAdaptive(), RecycledUniform()
    rcfg = {**ADAPT, "winner_tol": 1e-10, "precond": AMG_FROZEN}
    ucfg = {"name": "u", "tol": 1e-10, "max_iters": 2000, "chunk": 2, "winner_tol": 1e-10,
            "precond": AMG_FROZEN}  # fmt: skip
    for step in range(5):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s = rec(prob, rcfg)
        assert s.status == "certified" and s.chosen == best, step
        assert s.extra["precond_built"] == (step == 0)
        su = uni(prob, ucfg)
        assert su.chosen == best and su.extra["precond_built"] == (step == 0)
        prob = prob.observe(best)
    assert rec.rec.M_frozen is rec.rec.M_last


def test_frozen_preconditioner_rebuilds_when_observed_set_shrinks():
    prob = small_problem(12, "grid", tau=0.1)
    rec = RecycledAdaptive()
    rcfg = {**ADAPT, "winner_tol": 1e-10, "precond": AMG_FROZEN}
    later = prob.observe(int(prob.candidates[0]))
    assert rec(later, rcfg).extra["precond_built"]
    # prob lacks later's newest observation, so A_0 <= A_t fails: must rebuild.
    assert rec(prob, rcfg).extra["precond_built"]


@pytest.mark.parametrize("which", ["exact", "jacobi"])
def test_frozen_preconditioner_spectrum_bound(which):
    """spec(M^-1 A_t) within [lam_min(M^-1 A_0), (1 + theta_t) lam_max(M^-1 A_0)],
    theta_t = sigma^-2 lam_max(U^T A_0^-1 U) (recycling module docstring)."""
    prob = small_problem(13, "grid", tau=0.1)
    A0 = prob.A.toarray()
    M = A0 if which == "exact" else np.diag(np.diag(A0))
    picks = [int(c) for c in prob.candidates[:4]]
    lam0 = np.linalg.eigvals(np.linalg.solve(M, A0)).real
    t = prob
    for b in picks:
        t = t.observe(b)
    At = t.A.toarray()
    U = np.eye(prob.n)[:, picks]  # (n, k)
    theta = np.linalg.eigvalsh(U.T @ np.linalg.solve(A0, U)).max() / prob.sigma2
    lam = np.linalg.eigvals(np.linalg.solve(M, At)).real
    assert lam.min() >= lam0.min() * (1 - 1e-10)
    assert lam.max() <= (1 + theta) * lam0.max() * (1 + 1e-10)
    np.testing.assert_allclose(At - A0, U @ U.T / prob.sigma2, atol=1e-12)
    if which == "exact":  # M = A_0: the upper end is attained (rank-k update)
        assert lam.max() == pytest.approx(1 + theta, rel=1e-8)


def test_warm_preconditioner_switches_after_first_step():
    prob = small_problem(14, "grid", tau=0.1)
    rec = RecycledAdaptive()
    pc = {"kind": "amg", "max_coarse": 10, "warm": {"kind": "jacobi"}}
    rcfg = {**ADAPT, "winner_tol": 1e-10, "precond": pc}
    for step in range(4):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s = rec(prob, rcfg)
        assert s.status == "certified" and s.chosen == best, step
        assert s.extra["precond_kind"] == ("amg" if step == 0 else "jacobi")
        if step > 0:  # Jacobi applies are free in work_equiv: equals the matvec count
            assert s.work["work_equiv"] == s.work["matvecs"]
        prob = prob.observe(best)
    assert rcfg["precond"]["kind"] == "amg"  # the caller's config is not mutated
