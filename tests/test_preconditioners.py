"""SSOR with node orderings: SPD, matches the permuted formula, and PCG still converges."""

from __future__ import annotations

import numpy as np
import pytest

from src.acquisition.selectors import select_adaptive
from src.solvers.pcg import BlockPCG, WorkCounter
from src.solvers.preconditioners import ORDERINGS, SSOR, build_preconditioner, node_ordering
from tests.test_core import ADAPTIVE, dense_scores, small_problem


def _minv(M: SSOR, n: int) -> np.ndarray:
    return M.apply(np.eye(n))  # (n, n) = M^{-1}


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_ordering_is_permutation(ordering):
    prob = small_problem(0, kind="knn")
    p = node_ordering(prob.A, ordering, seed=5)
    assert np.array_equal(np.sort(p), np.arange(prob.n))


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("omega", [1.0, 1.5])
def test_ssor_inverse_is_spd_and_matches_formula(ordering, omega):
    prob = small_problem(1, kind="knn")
    M = SSOR(prob.A, omega, ordering=ordering, order_seed=3)
    Minv = _minv(M, prob.n)
    np.testing.assert_allclose(Minv, Minv.T, atol=1e-12)
    assert np.linalg.eigvalsh(0.5 * (Minv + Minv.T)).min() > 0.0
    # Dense reference: M_p = P^T M(B) P with B = A[p][:, p].
    p = M.perm
    B = prob.A.toarray()[np.ix_(p, p)]
    D = np.diag(np.diag(B))
    L, U = np.tril(B, -1), np.triu(B, 1)
    MB = (D + omega * L) @ np.linalg.inv(D) @ (D + omega * U) / (omega * (2.0 - omega))
    P = np.eye(prob.n)[p]  # (P x) = x[p]
    np.testing.assert_allclose(Minv, np.linalg.inv(P.T @ MB @ P), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_block_pcg_converges_with_ordering(ordering):
    prob = small_problem(2, kind="grid")
    M = build_preconditioner({"kind": "ssor", "omega": 1.2, "ordering": ordering}, prob.A)
    E = np.eye(prob.n)[:, prob.candidates]
    s = BlockPCG(prob.A, E, M, WorkCounter())
    s.step(np.arange(prob.candidates.size), 300)
    np.testing.assert_allclose(s.X, np.linalg.solve(prob.A.toarray(), E), atol=1e-9)


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("seed", [0, 1])
def test_adaptive_ssor_picks_exact_winner(ordering, seed):
    prob = small_problem(seed, kind="knn", tau=0.05)
    cfg = {**ADAPTIVE, "precond": {"kind": "ssor", "omega": 1.0, "ordering": ordering}}
    sel = select_adaptive(prob, cfg)
    g = dense_scores(prob)  # (m,) exact scores
    assert sel.status in {"certified", "eps_certified"}
    chosen_g = g[np.flatnonzero(prob.candidates == sel.chosen)[0]]
    assert g.max() - chosen_g <= 1e-9 * g.max()


def test_unknown_ordering_rejected():
    prob = small_problem(0)
    with pytest.raises(ValueError):
        node_ordering(prob.A, "metis")


def test_preconditioned_extremes_match_generalized_eig():
    import scipy.linalg as sla

    from src.solvers.preconditioners import Jacobi
    from src.solvers.spectrum import condition_numbers, preconditioned_extremes

    prob = small_problem(4, kind="knn", tau=0.05)
    A = prob.A.toarray()
    J = Jacobi(prob.A)
    lo, hi = preconditioned_extremes(prob.A, J.apply)
    assert hi / lo == pytest.approx(condition_numbers(prob.A)["kappa_jacobi"], rel=1e-8)
    M = SSOR(prob.A, 1.3, ordering="rcm")
    lo, hi = preconditioned_extremes(prob.A, M.apply)
    ev = sla.eigh(A, np.linalg.inv(M.apply(np.eye(prob.n))), eigvals_only=True)
    assert lo == pytest.approx(ev[0], rel=1e-8) and hi == pytest.approx(ev[-1], rel=1e-8)
    assert hi <= 1.0 + 1e-10  # SSOR: M - A is PSD, so lambda_max(M^-1 A) <= 1
