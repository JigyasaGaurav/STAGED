"""Gauss-Radau energy bounds: validity against dense truth, nesting inside the residual
intervals at the same iterate, and agreement of the certified winner."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.bounds import score_intervals
from src.acquisition.selectors import select_adaptive, select_direct
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import Identity, Jacobi
from tests.test_core import dense_scores, path_problem, small_problem


@pytest.mark.parametrize("precond", ["none", "jacobi"])
@pytest.mark.parametrize("kind,tau", [("grid", 0.05), ("knn", 0.2), ("grid", 1.0)])
def test_radau_energy_bound_holds_every_iteration(precond, kind, tau):
    prob = small_problem(7, kind=kind, tau=tau)
    A = prob.A.toarray()
    cand = prob.candidates
    S = np.linalg.inv(A)[:, cand]
    M = Identity() if precond == "none" else Jacobi(prob.A)
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, M, WorkCounter(), radau_mu=M.spectral_floor(prob.lam_floor))
    cols = np.arange(cand.size)
    for _ in range(80):
        err = S - s.X
        true_energy = np.einsum("ij,ij->j", err, A @ err)  # (m,)
        ub = s.energy_upper(cols)
        assert np.all(ub >= true_energy * (1 - 1e-9) - 1e-14)
        s.step(cols, 1)


def test_jacobi_spectral_floor_is_valid():
    prob = small_problem(2, kind="knn", tau=0.05)
    A = prob.A.toarray()
    d = np.sqrt(1.0 / np.diag(A))
    lam_H = np.linalg.eigvalsh(d[:, None] * A * d[None, :])[0]
    assert Jacobi(prob.A).spectral_floor(prob.lam_floor) <= lam_H


@pytest.mark.parametrize("use", ["both", "denominator"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_radau_intervals_contain_truth_and_nest(seed, use):
    prob = small_problem(seed, kind="knn", tau=0.05)
    g = dense_scores(prob)
    cand = prob.candidates
    M = Jacobi(prob.A)
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, M, WorkCounter(), radau_mu=M.spectral_floor(prob.lam_floor))
    cols = np.arange(cand.size)
    args = (cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor)
    for _ in range(60):
        s.step(cols, 1)
        AX, R = s.true_residual(cols, E)
        lo0, hi0 = score_intervals(s.X, AX, R, *args)
        lo, hi = score_intervals(s.X, AX, R, *args, energy_ub=s.energy_upper(cols), energy_use=use)
        tol = 1e-12 * max(1.0, g.max())
        assert np.all(lo <= g + tol) and np.all(g <= hi + tol)
        assert np.all(lo >= lo0 - tol) and np.all(hi <= hi0 + tol)  # never looser


RADAU = {
    "name": "adaptive_radau", "chunk": 4, "max_iters": 500, "eps_abs": 0.0, "eps_rel": 1e-9,
    "precond": {"kind": "jacobi"}, "bound": "radau",
}  # fmt: skip


@pytest.mark.parametrize("kind", ["grid", "knn"])
@pytest.mark.parametrize("seed", range(3))
def test_radau_selector_agrees_with_direct(kind, seed):
    prob = small_problem(seed, kind=kind, tau=0.05)
    ref, g = select_direct(prob, {"name": "d", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    sel = select_adaptive(prob, RADAU)
    assert sel.status in {"certified", "eps_certified"}
    chosen = g[np.flatnonzero(prob.candidates == sel.chosen)[0]]
    assert g.max() - chosen <= 1e-9 * g.max()
    assert sel.extra["radau_fallbacks"] == 0


def test_radau_exact_tie_never_claims_a_strict_winner():
    # Nodes 0 and 2 tie. CG converges exactly on 3 nodes, so the energy bound can collapse
    # to 0 and both intervals to the same point: then "regret <= 0" (eps rule) is a valid
    # certificate for either tied node, but a strict certificate must never appear.
    sel = select_adaptive(path_problem(), {**RADAU, "eps_rel": 0.0, "max_iters": 30})
    assert sel.status in {"cap_unresolved", "eps_certified"}
    assert sel.chosen in (0, 2) and sel.extra["final_gap"] <= 1e-15


def test_residual_mode_works_with_ssor():
    prob = small_problem(1)
    cfg = {**RADAU, "bound": "residual", "precond": {"kind": "ssor", "omega": 1.2}}
    assert select_adaptive(prob, cfg).status in {"certified", "eps_certified"}


@pytest.mark.parametrize(
    "bad",
    [{"diag_bound": "radius"}, {"radau_mu_safety": 1.5}, {"radau_mu_safety": 0.0},
     {"bound": "radau_typo"}],
)  # fmt: skip
def test_invalid_radau_configs_raise(bad):
    with pytest.raises(ValueError):
        select_adaptive(small_problem(0), {**RADAU, **bad})


def test_invalid_energy_use_raises_even_without_energy():
    prob = small_problem(0)
    cand = prob.candidates
    X = np.zeros((prob.n, cand.size))
    with pytest.raises(ValueError):
        score_intervals(
            X, X, np.eye(prob.n)[:, cand], cand, prob.targets, prob.A.diagonal(),
            prob.sigma2, prob.lam_floor, energy_use="nope",
        )  # fmt: skip


def test_unusable_gamma_falls_back_to_residual_exactly():
    prob = small_problem(4, kind="knn", tau=0.05)
    cand = prob.candidates
    M = Jacobi(prob.A)
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, M, WorkCounter(), radau_mu=M.spectral_floor(prob.lam_floor))
    cols = np.arange(cand.size)
    s.step(cols, 10)
    s.gamma[:] = np.nan
    ub = s.energy_upper(cols)
    assert np.all(np.isinf(ub))
    AX, R = s.true_residual(cols, E)
    args = (cand, prob.targets, prob.A.diagonal(), prob.sigma2, prob.lam_floor)
    lo0, hi0 = score_intervals(s.X, AX, R, *args)
    lo, hi = score_intervals(s.X, AX, R, *args, energy_ub=ub)
    np.testing.assert_array_equal(lo, lo0)
    np.testing.assert_array_equal(hi, hi0)


@pytest.mark.parametrize("precond", ["none", "jacobi"])
def test_radau_bound_valid_far_past_convergence(precond):
    # Run to the freeze; wherever the recursive and true residuals still agree (the drift
    # guard's condition), gamma*rho must bound the true energy error.
    prob = small_problem(9, kind="grid", tau=0.05)
    A = prob.A.toarray()
    cand = prob.candidates[:40]
    S = np.linalg.inv(A)[:, cand]
    M = Identity() if precond == "none" else Jacobi(prob.A)
    E = np.eye(prob.n)[:, cand]
    s = BlockPCG(prob.A, E, M, WorkCounter(), radau_mu=M.spectral_floor(prob.lam_floor))
    cols = np.arange(cand.size)
    for _ in range(400):
        s.step(cols, 1)
        _, R = s.true_residual(cols, E)
        tn = np.linalg.norm(R, axis=0)
        ok = np.linalg.norm(R - s.R, axis=0) <= 1e-3 * np.maximum(tn, 1e-300)
        err = S - s.X
        true_energy = np.einsum("ij,ij->j", err, A @ err)
        ub = s.energy_upper(cols)
        assert np.all((ub >= true_energy * (1 - 1e-6) - 1e-30)[ok])


@pytest.mark.parametrize("precond", ["none", "jacobi"])
@pytest.mark.parametrize("tau", [1e-3, 1e-5])
def test_corrected_bound_survives_stagnation_on_ill_conditioned_path(precond, tau):
    """Path Laplacian, n=400, run CG until it freezes. The selector's corrected bound
    (1+eta)(sqrt(gamma rho) + ||r_true - r_rec|| / sqrt(tau))^2 must dominate the true
    energy error with no absolute slack (the raw gamma*rho is off by up to 1e-40 here)."""
    import scipy.sparse as sp

    from src.gp.model import laplacian

    n = 400
    W = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr")
    A = (laplacian(W) + tau * sp.identity(n)).tocsr()
    cols = np.arange(0, n, 37)
    E = np.eye(n)[:, cols]
    S = np.linalg.solve(A.toarray(), E)
    M = Identity() if precond == "none" else Jacobi(A)
    s = BlockPCG(A, E, M, WorkCounter(), radau_mu=M.spectral_floor(tau))
    all_cols = np.arange(cols.size)
    for _ in range(3 * n):
        s.step(all_cols, 1)
        AX = A @ s.X
        R_true = E - AX
        delta = np.linalg.norm(R_true - s.R, axis=0)
        corrected = (1 + 1e-6) * (np.sqrt(s.energy_upper(all_cols)) + delta / np.sqrt(tau)) ** 2
        err = S - s.X
        true_energy = np.einsum("ij,ij->j", err, A @ err)
        assert np.all(corrected >= true_energy)
        if s.done.all():
            break
