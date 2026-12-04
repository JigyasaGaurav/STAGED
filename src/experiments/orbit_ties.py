"""Task `orbit_ties`: strict certified selection vs orbit certificates on symmetric problems.

Instance families (all with a known mirror map, nodes relabelled at random):
- mirror_path: path of random length, mirror-symmetric weights;
- mirror_grid: 2D grid, edge weights averaged with their reflection x -> side-1-x.
Optional perturbations (negative controls, the symmetry must then be REJECTED):
- asym_obs: one observation at a node whose mirror image is not observed;
- asym_weight: one edge weight times (1 + 1e-3).
Symmetric instances may also get observations in mirror pairs (symmetry kept).

The precision is built as A = D - W + tau I + diag(obs / sigma2) with every degree summed
over the SORTED incident weights, so mirror nodes get bit-identical degrees (an unsorted
row sum over 3-4 terms can differ in the last bit and break exact symmetry).

Reference: dense float64 solve; the maximizer set is every candidate within a relative
1e-12 of the best score. A pick is correct (is_best) if it lies in that set.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from src.acquisition.bounds import exact_scores
from src.acquisition.orbits import select_orbit
from src.acquisition.registry import make_selector
from src.gp.model import GraphGPProblem
from src.utils.io import append_jsonl, seed_everything

TIE_RTOL = 1e-12  # maximizer-set tolerance on the dense reference (float64 solve error ~1e-15)


def precision(n: int, rows: np.ndarray, cols: np.ndarray, w: np.ndarray, tau: float,
              obs: np.ndarray, sigma2: float) -> sp.csr_matrix:  # fmt: skip
    """A = D - W + tau I + diag(1/sigma2 on obs); undirected edges (rows[k], cols[k], w[k])."""
    inc: list[list[float]] = [[] for _ in range(n)]
    for r, c, x in zip(rows, cols, w, strict=True):
        inc[r].append(float(x))
        inc[c].append(float(x))
    deg = np.array([sum(sorted(v)) for v in inc])  # (n,) order-independent float sums
    W = sp.coo_matrix((np.r_[w, w], (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n))
    d = deg + tau
    d[obs] += 1.0 / sigma2
    return (sp.diags(d) - W).tocsr()


def mirror_path(rng: np.random.Generator, length: int) -> tuple[np.ndarray, ...]:
    """Edges of a path 0..L-1 with mirror-symmetric weights, plus the mirror map."""
    w = rng.uniform(0.5, 1.5, length - 1)
    w = (w + w[::-1]) / 2  # exactly symmetric: a + b == b + a in IEEE arithmetic
    rows = np.arange(length - 1)
    return rows, rows + 1, w, np.arange(length)[::-1].copy()


def mirror_grid(rng: np.random.Generator, side: int) -> tuple[np.ndarray, ...]:
    """2D 5-point grid (node = y * side + x), weights symmetric under x -> side-1-x."""
    idx = np.arange(side * side).reshape(side, side)
    mirror = idx[:, ::-1].ravel()  # node -> its reflection
    h = rng.uniform(0.5, 1.5, (side, side - 1))  # edge (y, x)-(y, x+1)
    h = (h + h[:, ::-1]) / 2  # reflection maps edge x to edge side-2-x
    v = rng.uniform(0.5, 1.5, (side - 1, side))  # edge (y, x)-(y+1, x)
    v = (v + v[:, ::-1]) / 2
    rows = np.r_[idx[:, :-1].ravel(), idx[:-1, :].ravel()]
    cols = np.r_[idx[:, 1:].ravel(), idx[1:, :].ravel()]
    return rows, cols, np.r_[h.ravel(), v.ravel()], mirror


def make_instance(
    rng: np.random.Generator, icfg: dict[str, Any]
) -> tuple[GraphGPProblem, np.ndarray, dict]:
    kind, perturb = icfg["kind"], icfg.get("perturb", "none")
    if kind == "mirror_path":
        size = int(rng.integers(icfg["length_low"], icfg["length_high"] + 1))
        rows, cols, w, mirror = mirror_path(rng, size)
    elif kind == "mirror_grid":
        size = int(icfg["side"])
        rows, cols, w, mirror = mirror_grid(rng, size)
    else:
        raise ValueError(f"unknown instance kind {kind!r}")
    n = mirror.size
    tau = float(rng.choice(icfg["taus"]))
    sigma2 = float(icfg.get("sigma2", 0.5))
    # observations in mirror pairs (keeps the symmetry)
    obs = rng.choice(n, size=int(icfg.get("n_obs_pairs", 0)), replace=False)
    obs = np.unique(np.r_[obs, mirror[obs]])
    if perturb == "asym_obs":
        free = np.flatnonzero((mirror != np.arange(n)) & ~np.isin(np.arange(n), obs))
        obs = np.r_[obs, rng.choice(free)]
    if perturb == "asym_weight":
        w = w.copy()
        w[rng.integers(w.size)] *= 1.0 + 1e-3
    A = precision(n, rows, cols, w, tau, obs.astype(int), sigma2)
    # candidate pool closed under the mirror map: random orbits, never observed nodes
    reps = np.unique(np.minimum(np.arange(n), mirror))
    reps = reps[~np.isin(reps, obs) & ~np.isin(mirror[reps], obs)]
    k = min(int(icfg.get("pool_orbits", reps.size)), reps.size)
    pick = rng.choice(reps, size=k, replace=False)
    cand = np.unique(np.r_[pick, mirror[pick]])
    # random relabelling so the mirror map is not visible in the node order
    p = rng.permutation(n)  # new label of old node i is inv[i]
    inv = np.argsort(p)
    A = A[p][:, p].tocsr()
    mirror_new = inv[mirror[p]]
    prob = GraphGPProblem(A, np.sort(inv[cand]), np.arange(n), sigma2, tau, np.sort(inv[obs]))
    return prob, mirror_new, {"kind": kind, "size": size, "n": n, "tau": tau, "perturb": perturb}


def reference(prob: GraphGPProblem) -> np.ndarray:
    E = np.zeros((prob.n, prob.candidates.size))  # (n, m)
    E[prob.candidates, np.arange(prob.candidates.size)] = 1.0
    S = np.linalg.solve(prob.A.toarray(), E)  # (n, m) dense: instances are small
    return exact_scores(S, prob.candidates, prob.targets, prob.sigma2)


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    shard = cfg["output"].get("shard")  # sharded launches (scripts/launch_pool.sh): one file each
    metrics = run_dir / (f"metrics_{shard}.jsonl" if shard else "metrics.jsonl")
    if metrics.exists():
        raise FileExistsError(f"{metrics} exists; this task does not resume, use a new run dir")
    for seed in cfg["seeds"]:
        rng = seed_everything(int(seed))
        for fam in cfg["families"]:
            for inst in range(int(cfg["n_instances"])):
                prob, mirror, meta = make_instance(rng, fam)
                g = reference(prob)
                gmax = g.max()
                best = set(prob.candidates[g >= gmax * (1 - TIE_RTOL)].tolist())
                second = np.max(g[g < gmax * (1 - TIE_RTOL)], initial=0.0)
                for m in cfg["methods"]:
                    t0 = time.perf_counter()
                    if m["type"] == "orbit":
                        sel, _ = select_orbit(prob, m, [mirror])
                    else:
                        sel = make_selector(m)(prob, m)
                    rec = {"seed": int(seed), "family": fam["name"], "instance": inst, **meta,
                           "n_candidates": int(prob.candidates.size), "max_set_size": len(best),
                           "true_rel_gap_orbits": float((gmax - second) / gmax),
                           **sel.as_record(), "is_best": int(sel.chosen) in best,
                           "elapsed": time.perf_counter() - t0}  # fmt: skip
                    append_jsonl(metrics, rec)
        print(f"seed {seed} done", flush=True)
