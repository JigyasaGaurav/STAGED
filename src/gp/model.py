"""Graph GP: prior precision Q = L + tau I and the posterior precision after noisy picks.

A = Q + sigma^-2 sum_{j in O} e_j e_j^T,   C = A^{-1}.
Because L is PSD and the observation term is PSD, lambda_min(A) >= tau. That spectral
floor is what makes the residual bounds in `acquisition.bounds` certified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.graphs.build import build_graph


def laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(W.sum(axis=1)).ravel()  # (n,)
    return (sp.diags(deg) - W).tocsr()


@dataclass
class GraphGPProblem:
    """One greedy acquisition step: posterior precision, pools, and noise."""

    A: sp.csr_matrix  # (n, n) posterior precision, SPD
    candidates: np.ndarray  # (m,) eligible node ids
    targets: np.ndarray  # (t,) target node ids (rows kept by R)
    sigma2: float
    lam_floor: float  # certified lower bound on lambda_min(A)
    observed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    coords: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def observe(self, j: int) -> GraphGPProblem:
        """Prospective update after picking j (outcome not needed): A += sigma^-2 e_j e_j^T."""
        A = self.A.tolil(copy=True)
        A[j, j] += 1.0 / self.sigma2
        return GraphGPProblem(
            A=A.tocsr(),
            candidates=self.candidates[self.candidates != j],
            targets=self.targets,
            sigma2=self.sigma2,
            lam_floor=self.lam_floor,  # adding a PSD term cannot lower lambda_min
            observed=np.append(self.observed, j),
            coords=self.coords,
        )


def _target_set(cfg: dict[str, Any], coords: np.ndarray) -> np.ndarray:
    kind = cfg["kind"]
    if kind == "all":
        return np.arange(coords.shape[0])
    if kind == "region":
        c = np.asarray(cfg["center"], dtype=float)
        return np.flatnonzero(np.linalg.norm(coords - c, axis=1) <= cfg["radius"])
    raise ValueError(f"unknown target kind: {kind}")


def build_problem(cfg: dict[str, Any], rng: np.random.Generator) -> GraphGPProblem:
    """Build graph, prior, observation mask, candidate pool and targets from config."""
    W, coords = build_graph(cfg["graph"], rng)
    n = W.shape[0]
    tau, sigma2 = float(cfg["gp"]["tau"]), float(cfg["gp"]["sigma2"])
    n_obs = int(cfg["gp"]["n_observed"])
    observed = np.sort(rng.choice(n, size=n_obs, replace=False))
    obs_diag = np.zeros(n)
    obs_diag[observed] = 1.0 / sigma2
    A = (laplacian(W) + sp.diags(tau + obs_diag)).tocsr()

    unobserved = np.setdiff1d(np.arange(n), observed)
    pool = cfg["pool"]
    if pool["kind"] == "all":
        candidates = unobserved
    elif pool["kind"] == "random":
        size = min(int(pool["size"]), unobserved.size)
        candidates = np.sort(rng.choice(unobserved, size=size, replace=False))
    else:
        raise ValueError(f"unknown pool kind: {pool['kind']}")

    targets = _target_set(cfg["targets"], coords)
    if targets.size == 0:
        raise ValueError("empty target set")
    return GraphGPProblem(A, candidates, targets, sigma2, tau, observed, coords)
