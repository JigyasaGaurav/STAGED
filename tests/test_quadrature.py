"""Gauss-Radau error bounds (030): upper, monotone in k, exact on breakdown, certified picks."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.patch import select_patch_adaptive, select_patch_oracle
from src.acquisition.selectors import select_direct
from src.acquisition.two_level import select_two_level_patch
from src.solvers.quadrature import radau_error_bounds
from tests.test_core import small_problem

CFG = {"name": "rad", "chunk": 2, "max_iters": 2000, "eps_abs": 0.0, "eps_rel": 0.0,
       "precond": {"kind": "jacobi"}, "diag_bound": "quadratic", "patch_radius": 1}  # fmt: skip


def _spd(n: int, seed: int) -> tuple[sp.csr_matrix, float]:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.geomspace(0.05, 20.0, n)
    return sp.csr_matrix(Q @ np.diag(lam) @ Q.T), float(lam[0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_radau_bounds_are_upper_and_monotone(seed):
    A, lmin = _spd(80, seed)
    R = np.random.default_rng(seed + 10).standard_normal((80, 6))  # (n, m)
    Ainv = np.linalg.inv(A.toarray())
    e_true = np.einsum("ij,ij->j", R, Ainv @ R)  # r^T A^{-1} r
    err_true = np.linalg.norm(Ainv @ R, axis=0)  # ||A^{-1} r||
    prev_e, prev_d = np.inf, np.inf
    for k in range(0, 16):
        en, err = radau_error_bounds(A, R, k, 0.999 * lmin)
        assert (en >= e_true * (1 - 1e-10)).all() and (err >= err_true * (1 - 1e-10)).all()
        assert (en <= prev_e * (1 + 1e-10)).all() and (err <= prev_d * (1 + 1e-10)).all()
        prev_e, prev_d = en, err
    # k = 0 is the plain residual bound; a large k is far tighter on this spread spectrum.
    en0, err0 = radau_error_bounds(A, R, 0, lmin)
    np.testing.assert_allclose(err0, np.linalg.norm(R, axis=0) / lmin)
    np.testing.assert_allclose(en0, np.linalg.norm(R, axis=0) ** 2 / lmin)
    assert np.median(prev_d / err_true) < 0.5 * np.median(err0 / err_true)


def test_breakdown_gives_exact_values():
    """A with 4 distinct eigenvalues: Lanczos breaks down at step 4, the rule is then exact."""
    lam = np.repeat([0.5, 1.0, 3.0, 7.0], 5)  # n = 20
    A = sp.diags(lam).tocsr()
    R = np.random.default_rng(3).standard_normal((20, 3))
    en, err = radau_error_bounds(A, R, 9, 0.5)
    np.testing.assert_allclose(en, np.sum(R**2 / lam[:, None], axis=0), rtol=1e-10)
    np.testing.assert_allclose(err, np.linalg.norm(R / lam[:, None], axis=0), rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1])
def test_radau_warm_start_certified_and_exact(seed):
    """Patch and two-level selectors with a Radau radius pick the direct winner; the Radau
    radius retires at least as much before PCG and contains the exact error (oracle)."""
    prob = small_problem(seed, kind="knn", tau=0.05)
    _, g = select_direct(prob, {"name": "d", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    best = int(prob.candidates[np.argmax(g)])
    base = select_patch_adaptive(prob, CFG)
    rad = select_patch_adaptive(prob, {**CFG, "radau": {"k": 6}})
    assert base.chosen == rad.chosen == best and rad.status == "certified"
    assert rad.extra["warm_retired_frac"] >= base.extra["warm_retired_frac"]
    assert rad.extra["radau_over_residual_median"] <= 1.0
    np.random.seed(seed)
    tl = select_two_level_patch(
        prob, {**CFG, "order": "lc", "coarse": {"kind": "sa", "levels": 1}, "radau": {"k": 6}}
    )
    assert tl.chosen == best
    orc = select_patch_oracle(
        prob, {**CFG, "ordering": "MMD_AT_PLUS_A", "batch": 64, "radau": {"k": 6}}
    )
    assert orc.extra["intervals_contain_exact"] and orc.extra["chi_radau_min"] >= 1.0 - 1e-10


@pytest.mark.parametrize("seed", [0, 1])
def test_radau_checks_during_elimination(seed):
    """Radau radius at PCG checks (every round) stays certified, exact, and charges its work."""
    prob = small_problem(seed, kind="knn", tau=0.05)
    _, g = select_direct(prob, {"name": "d", "ordering": "MMD_AT_PLUS_A", "batch": 64})
    best = int(prob.candidates[np.argmax(g)])
    base = select_patch_adaptive(prob, CFG)
    rad = select_patch_adaptive(prob, {**CFG, "radau": {"k": 4, "every": 1}})
    assert rad.chosen == best and rad.status == "certified"
    assert rad.extra["iters_max"] <= base.extra["iters_max"]
