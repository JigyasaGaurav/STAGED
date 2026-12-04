"""Rounding-aware certificate: Gershgorin floor, exact-rational containment, exact ties."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

from src.acquisition.bounds import gamma, gershgorin_floor
from src.acquisition.selectors import select_adaptive
from src.gp.model import GraphGPProblem, laplacian
from tests.test_core import dense_scores, small_problem

STRICT = {
    "name": "a", "chunk": 1, "max_iters": 300, "eps_abs": 0.0, "eps_rel": 0.0,
    "precond": {"kind": "jacobi"}, "keep_intervals": True,
}  # fmt: skip


def mirror_path(seed: int) -> GraphGPProblem:
    """Path with mirror-symmetric weights, nodes relabelled at random; candidates = the two ends.

    The stored matrix is exactly invariant under the mirror map (every float sum involved
    has at most two terms, and a + b == b + a in IEEE arithmetic), so the two candidate
    scores of the STORED matrix tie exactly.
    """
    rng = np.random.default_rng(seed)
    L = int(rng.integers(3, 60))
    tau = float(rng.choice([1.0, 0.1, 0.01]))
    w = rng.uniform(0.5, 1.5, L - 1)
    w = (w + w[::-1]) / 2  # (L-1,) mirror-symmetric
    W = sp.diags([w, w], [1, -1], shape=(L, L)).toarray()
    p = rng.permutation(L)
    W = W[np.ix_(p, p)]
    inv = np.argsort(p)
    A = (laplacian(sp.csr_matrix(W)) + tau * sp.identity(L)).tocsr()
    return GraphGPProblem(A, np.sort(inv[[0, L - 1]]), np.arange(L), 0.5, tau)


def exact_rational_scores(prob: GraphGPProblem) -> list[Fraction]:
    """Scores of the stored float matrix in exact rational arithmetic (Gauss-Jordan)."""
    n = prob.n
    Ad = prob.A.toarray()
    M = [[Fraction(float(Ad[i, j])) for j in range(n)] + [Fraction(int(i == j)) for j in range(n)]
         for i in range(n)]  # fmt: skip
    for c in range(n):
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c], strict=True)]
    C = [row[n:] for row in M]
    s2 = Fraction(prob.sigma2)
    out = []
    for i in prob.candidates:
        num = sum(C[t][i] ** 2 for t in prob.targets)
        out.append(num / (s2 + C[i][i]))
    return out


def test_gamma():
    assert gamma(0) == 0.0
    assert gamma(10) == pytest.approx(10 * 2.0**-53, rel=1e-12)
    with pytest.raises(ValueError):
        gamma(2.0**53)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_gershgorin_floor_is_below_lambda_min_and_near_tau(seed):
    prob = mirror_path(seed)
    lam = gershgorin_floor(prob.A)
    lam_min = np.linalg.eigvalsh(prob.A.toarray()).min()
    assert lam <= lam_min
    assert lam == pytest.approx(prob.lam_floor, rel=1e-12)  # Laplacian + tau I: tight


@pytest.mark.parametrize("seed", [325, 591, 7, 11])
def test_fp_intervals_contain_exact_rational_scores(seed):
    prob = mirror_path(seed)
    exact = exact_rational_scores(prob)
    sel = select_adaptive(prob, {**STRICT, "fp_safe": True, "max_iters": 60})
    for lo, hi, g in zip(sel.extra["lo"], sel.extra["hi"], exact, strict=True):
        assert Fraction(float(lo)) <= g <= Fraction(float(hi))
    assert exact[0] == exact[1]  # the construction really is an exact tie


@pytest.mark.parametrize("seed", [25, 162, 325, 591])
def test_plain_certificate_fails_on_exact_tie_fp_safe_does_not(seed):
    """Known answer: exact tie, so no strict order may be certified.

    These seeds are cases where the plain (real-arithmetic) certificate collapses to
    zero-width intervals that differ by an ulp and claims a strict winner.
    """
    prob = mirror_path(seed)
    plain = select_adaptive(prob, STRICT)
    safe = select_adaptive(prob, {**STRICT, "fp_safe": True})
    assert plain.status == "certified"  # documents the failure mode
    assert safe.status != "certified"
    assert np.all(safe.extra["hi"] > safe.extra["lo"])


@pytest.mark.parametrize("fp_eta", ["cheap", "exact"])
def test_fp_safe_picks_exact_winner_on_grid(fp_eta):
    prob = small_problem(0)
    ref_pick = int(prob.candidates[np.argmax(dense_scores(prob))])
    cfg = {**STRICT, "eps_rel": 1e-9, "max_iters": 500, "fp_safe": True, "fp_eta": fp_eta}
    sel = select_adaptive(prob, cfg)
    assert sel.status in ("certified", "eps_certified")
    assert sel.chosen == ref_pick
    assert sel.extra["fp_lam"] <= prob.lam_floor
    assert sel.extra["fp_max_eta_over_r"] > 0.0


@pytest.mark.parametrize("seed", [7, 25, 591])
def test_eta_norm_bounds_true_residual_error(seed):
    """||r^ - r|| (exact rationals) <= exact-mode bound <= cheap-mode bound."""
    from src.acquisition.bounds import residual_error_norm

    prob = mirror_path(seed)
    n, cand = prob.n, prob.candidates
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, cand.size)) * 10.0 ** rng.integers(-3, 3)  # (n, m) any iterate
    E = np.zeros((n, cand.size))
    E[cand, np.arange(cand.size)] = 1.0
    R_hat = E - prob.A @ X  # computed residual, as in BlockPCG.true_residual
    Ad = prob.A.toarray()
    err = np.zeros(cand.size)
    for j in range(cand.size):
        sq = Fraction(0)
        for i in range(n):
            r_ij = Fraction(float(E[i, j])) - sum(
                Fraction(float(Ad[i, k])) * Fraction(float(X[k, j])) for k in range(n) if Ad[i, k]
            )
            sq += (Fraction(float(R_hat[i, j])) - r_ij) ** 2
        err[j] = float(sq) ** 0.5
    exact = residual_error_norm(prob.A, X, cand, "exact")
    cheap = residual_error_norm(prob.A, X, cand, "cheap")
    assert np.all(err <= exact) and np.all(exact <= cheap)
