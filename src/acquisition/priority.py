"""Priority-interval audit of a greedy path (idea 037, queue 92).

Two target groups T1, T2 with weights W(alpha) = alpha W1 + (1 - alpha) W2, where W_g is the
indicator of T_g divided by |T_g| (equal trace 1). For a fixed posterior covariance C the score
    g_i(alpha) = e_i^T C W(alpha) C e_i / (sigma2 + C_ii) = alpha g1_i + (1 - alpha) g2_i
is affine in alpha, with g_g the group scores from the same columns. At one greedy state the
winner b stays the unique argmax on the open interval where every
    D_i(alpha) = g_b(alpha) - g_i(alpha) = c_i + (a_i - c_i) alpha,
    a_i = g1_b - g1_i,  c_i = g2_b - g2_i,
is positive. Intersecting these intervals over the steps of the path gives the alpha range on
which the WHOLE greedy path is unchanged: by induction the states (observed sets) are identical
on that range, so each step's interval applies. W(alpha) is diagonal and nonnegative, so 031's
submodularity also holds for every alpha.
This module computes the exact interval (dense C); a certified version would replace a_i, c_i
by interval bounds from the PCG residuals.
"""

from __future__ import annotations

import numpy as np


def group_gains(
    C: np.ndarray, cand: np.ndarray, T1: np.ndarray, T2: np.ndarray, sigma2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized group scores (g1, g2), each (m,): ||C[T_g, i]||^2 / |T_g| / (sigma2 + C_ii)."""
    den = sigma2 + C[cand, cand]  # (m,)
    out = []
    for T in (T1, T2):
        block = C[np.ix_(T, cand)]  # (|T|, m)
        out.append(np.einsum("tm,tm->m", block, block) / T.size / den)
    return out[0], out[1]


def stability_interval(
    g1: np.ndarray, g2: np.ndarray, jb: int, alpha0: float
) -> tuple[float, float, int, int]:
    """Closed alpha interval [lo, hi] within [0, 1] where column jb is the (weak) argmax.

    Strict uniqueness holds on the interior. Requires jb to be the strict argmax at alpha0.
    Returns (lo, hi, i_lo, i_hi): the competitor columns that bind each end (-1: the end is 0 or 1).
    """
    a = g1[jb] - g1  # (m,)
    c = g2[jb] - g2
    d0 = c + (a - c) * alpha0
    others = np.arange(g1.size) != jb
    if np.any(d0[others] <= 0.0):
        raise ValueError("jb is not the strict argmax at alpha0")
    lo, hi, i_lo, i_hi = 0.0, 1.0, -1, -1
    s = a - c  # slope of D_i
    for i in np.flatnonzero(others & (s != 0.0)):
        root = -c[i] / s[i]  # D_i(root) = 0
        if s[i] > 0.0 and root > lo:  # D_i increasing: need alpha > root
            lo, i_lo = float(root), int(i)
        elif s[i] < 0.0 and root < hi:  # decreasing: need alpha < root
            hi, i_hi = float(root), int(i)
    return lo, hi, i_lo, i_hi
