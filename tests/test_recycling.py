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
    stall_cap,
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


def test_cold_polish_gives_near_exact_warm_starts_and_same_picks():
    """Known answer: exact cold columns -> the next warm residual is only r_i - gamma_i r_b."""
    prob = small_problem(15, "grid", tau=0.1)
    plain, pol = RecycledAdaptive(), RecycledAdaptive()
    pc = {"kind": "amg", "max_coarse": 10, "warm": {"kind": "jacobi"}}
    base = {**ADAPT, "winner_tol": 1e-12, "precond": pc}
    pcfg = {**base, "cold_polish_tol": 1e-12}
    for step in range(3):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s0, s1 = plain(prob, base), pol(prob, pcfg)
        assert s0.chosen == s1.chosen == best and s1.status == "certified", step
        assert ("polish_matvecs" in s1.extra) == (step == 0)
        assert "polish_matvecs" not in s0.extra
        if step == 0:
            assert s1.extra["polish_matvecs"] > 0 and s1.extra["polish_capped"] == 0
            assert s1.work["matvecs"] > s0.work["matvecs"]
        if step == 1:
            assert s1.extra["warm_res_median"] < 1e-10 < s0.extra["warm_res_median"]
        prob = prob.observe(best)


def test_polish_decision_known_answers():
    from src.acquisition.recycling import polish_decision

    # cold_res 1e-4 -> tol 1e-8 is the same log-distance again: cost = cold_seconds = 10.
    # saving = 2 s * (300 - 60) / 300 = 1.6 s per remaining step.
    go, saving, cost = polish_decision(10, 2.0, 300, 60, 10.0, 1e-4, 1e-8, 1.0)
    assert go and saving == pytest.approx(1.6) and cost == pytest.approx(10.0)
    assert not polish_decision(5, 2.0, 300, 60, 10.0, 1e-4, 1e-8, 1.0)[0]  # 8 < 10
    assert not polish_decision(10, 2.0, 300, 60, 10.0, 1e-4, 1e-8, 2.0)[0]  # margin 2: 16 < 20
    at_tol = polish_decision(100, 2.0, 300, 60, 10.0, 1e-9, 1e-8, 1.0)
    assert at_tol == (False, pytest.approx(1.6), 0.0)
    assert polish_decision(100, 2.0, 60, 60, 10.0, 1e-4, 1e-8, 1.0)[:2] == (False, 0.0)  # at floor


@pytest.mark.parametrize("horizon", [2, 1000])
def test_adaptive_polish_runs_once_with_cold_amg_and_keeps_exact_picks(horizon):
    """margin 0: polish iff any step-1 work above the check floor remains to be saved."""
    prob = small_problem(15, "grid", tau=0.1)
    sel = RecycledAdaptive()
    pc = {"kind": "amg", "max_coarse": 10, "warm": {"kind": "jacobi"}}
    cfg = {**ADAPT, "winner_tol": 1e-6, "precond": pc,
           "adaptive_polish": {"horizon": horizon, "tol": 1e-12, "margin": 0.0}}  # fmt: skip
    for step in range(4):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s = sel(prob, cfg)
        assert s.chosen == best and s.status == "certified", step
        assert ("ap_polish" in s.extra) == (step == 1)
        polished = step == 1 and horizon == 1000
        assert ("polish_matvecs" in s.extra) == polished
        if step == 1:
            assert s.extra["ap_remaining"] == horizon - 2
            assert s.extra["ap_polish"] == polished
        if polished:  # AMG applies of the polish are counted at AMG cost on a Jacobi step
            assert s.extra["polish_precond_applies"] > 0
            amg = 3.0 * s.extra["polish_precond_applies"]
            assert s.work["work_equiv"] == s.work["matvecs"] + amg
        if step == 2 and horizon == 1000:
            assert s.extra["warm_res_median"] < 1e-10
        prob = prob.observe(best)


def test_stall_fallback_switches_to_cold_amg_and_keeps_exact_picks():
    """K = 1 forces the fallback on any warm step not certified in one chunk; a huge K never
    triggers it and must reproduce the plain hybrid exactly (same picks, same work)."""
    prob = small_problem(15, "grid", tau=0.01)
    plain, forced, never = RecycledAdaptive(), RecycledAdaptive(), RecycledAdaptive()
    pc = {"kind": "amg", "max_coarse": 10, "warm": {"kind": "jacobi"}}
    base = {**ADAPT, "winner_tol": 1e-6, "precond": pc}
    fcfg = {**base, "stall_fallback": {"max_iters": 1}}
    ncfg = {**base, "stall_fallback": {"max_iters": 10**6}}
    n_fallback = 0
    for step in range(5):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s0, s1, s2 = plain(prob, base), forced(prob, fcfg), never(prob, ncfg)
        for s in (s0, s1, s2):
            assert s.chosen == best and s.status == "certified", step
        assert ("stall_fallback" in s1.extra) == (step > 0)
        assert not s2.extra.get("stall_fallback", False)
        assert s2.work["matvecs"] == s0.work["matvecs"]
        if s1.extra.get("stall_fallback"):
            n_fallback += 1
            assert s1.extra["fallback_kind"] == "amg"
            assert s1.extra["fallback_precond_applies"] > 0
            amg = 3.0 * s1.extra["fallback_precond_applies"]
            assert s1.work["work_equiv"] == s1.work["matvecs"] + amg
            assert s1.extra["iters_max"] > s1.extra["fallback_stage1_iters_max"]
        prob = prob.observe(best)
    assert n_fallback >= 1


def test_stall_cap_fixed_and_adaptive():
    """Fixed K passes through; adaptive K = max(floor, ceil(c * running max)), floor first."""
    assert stall_cap({"max_iters": 200}, [5, 900]) == 200
    assert stall_cap({"mult": 2.0, "floor": 50}, []) == 50
    assert stall_cap({"mult": 2.0, "floor": 50}, [0, 4, 0]) == 50
    assert stall_cap({"mult": 2.0, "floor": 50}, [0, 48, 4]) == 96
    assert stall_cap({"mult": 1.5, "floor": 10}, [7]) == 11
    for bad in ({"max_iters": 0}, {"mult": 0.0}, {"max_iters": 5, "mult": 2.0}):
        with pytest.raises(ValueError):
            stall_cap(bad, [])


def test_adaptive_stall_cap_tracks_resolved_warm_steps():
    """The cap logged at each warm step equals stall_cap of the earlier resolved warm steps'
    iters_max; picks stay exact; a huge floor reproduces the plain hybrid's work."""
    prob = small_problem(15, "grid", tau=0.01)
    plain, ada, big = RecycledAdaptive(), RecycledAdaptive(), RecycledAdaptive()
    pc = {"kind": "amg", "max_coarse": 10, "warm": {"kind": "jacobi"}}
    base = {**ADAPT, "winner_tol": 1e-6, "precond": pc}
    sf = {"mult": 1.0, "floor": 1}
    acfg = {**base, "stall_fallback": sf}
    bcfg = {**base, "stall_fallback": {"mult": 2.0, "floor": 10**6}}
    hist: list[int] = []
    for step in range(5):
        best = int(prob.candidates[np.argmax(dense_scores(prob))])
        s0, s1, s2 = plain(prob, base), ada(prob, acfg), big(prob, bcfg)
        for s in (s0, s1, s2):
            assert s.chosen == best and s.status == "certified", step
        assert s2.work["matvecs"] == s0.work["matvecs"]
        if step > 0:
            assert s1.extra["stall_cap"] == stall_cap(sf, hist)
            if not s1.extra["stall_fallback"]:
                hist.append(s1.extra["iters_max"])
        prob = prob.observe(best)
