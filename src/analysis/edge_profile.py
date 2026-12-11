"""Task `edge_profile`: link-length profile of graphs (idea 055, queue 124).

For each named graph config, builds the graph (seeded from `seed`) and reports its Euclidean
edge lengths in units of the graph's own median edge length (the unit the support-graph
preconditioner uses to call an edge "long", 053) and in units of the domain size (coords in
the unit box; 051 showed that fill blow-up is set by absolute link length). Writes
edge_profile.{json,md,pdf} into the run dir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from src.graphs.build import build_graph  # noqa: E402
from src.utils.io import seed_everything, write_json  # noqa: E402


def edge_lengths(W: sp.csr_matrix, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lengths and weights of the undirected edges (upper triangle): (m,), (m,)."""
    U = sp.triu(W, k=1).tocoo()
    return np.linalg.norm(coords[U.row] - coords[U.col], axis=1), U.data  # (m, d) -> (m,)


def profile(
    W: sp.csr_matrix, coords: np.ndarray, radii: list[float], quantiles: list[float]
) -> dict[str, Any]:
    """Summary of one graph's link lengths (see module docstring)."""
    length, w = edge_lengths(W, coords)
    med = float(np.median(length))
    ratio = length / med  # (m,)
    deg = np.diff(W.indptr)  # (n,) unweighted degree
    row: dict[str, Any] = {
        "n": int(W.shape[0]),
        "n_edges": int(length.size),
        "mean_degree": float(deg.mean()),
        "max_degree": int(deg.max()),
        "median_length_box": med,
        "max_length_box": float(length.max()),
    }
    for q in quantiles:
        row[f"ratio_q{q:g}"] = float(np.quantile(ratio, q))
    for r in radii:
        long = ratio > r
        row[f"frac_long_r{r:g}"] = float(long.mean())
        row[f"weight_frac_long_r{r:g}"] = float(w[long].sum() / w.sum())
    return row


def _md(rows: dict[str, dict[str, Any]]) -> str:
    keys = [k for k in next(iter(rows.values())) if k != "ratios"]
    lines = ["| graph | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in rows.items():
        cells = [f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(cfg: dict[str, Any], run_dir: Path) -> None:
    rows: dict[str, dict[str, Any]] = {}
    ratios: dict[str, np.ndarray] = {}
    for name, gcfg in cfg["graphs"].items():
        rng = seed_everything(int(cfg["seed"]))
        W, coords = build_graph(dict(gcfg), rng)
        rows[name] = profile(W, coords, list(cfg["radii"]), list(cfg["quantiles"]))
        length, _ = edge_lengths(W, coords)
        ratios[name] = length / np.median(length)
        print(name, rows[name], flush=True)
    write_json(run_dir / "edge_profile.json", rows)
    (run_dir / "edge_profile.md").write_text(_md(rows))
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    hi = max(float(np.quantile(r, 0.999)) for r in ratios.values())
    bins = np.linspace(0.0, hi, int(cfg.get("bins", 80)))
    for name, r in ratios.items():
        ax.hist(np.clip(r, 0, hi), bins=bins, histtype="step", density=True, label=name)
    for rad in cfg["radii"]:
        ax.axvline(rad, color="grey", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("edge length / median edge length")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run_dir / "edge_profile.pdf")
    print(f"wrote {run_dir}/edge_profile.{{json,md,pdf}}")
