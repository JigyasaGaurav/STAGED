"""Task `long_edge_summary`: how long-range edges move direct fill vs certified PCG work (idea 049).

Each run dir holds one grid (dim, side) swept over `graph.long_frac` and `gp.tau`. Per seed and
tau, every quantity at long_frac f is divided by the same seed's value at f = 0 (paired: same
grid weights, since the long edges are drawn after the grid). Quantities:
- best direct: min over `direct_methods` of Cholesky factor flops (fill does not depend on tau);
  also its direct cost (factor + one solve pair per candidate, as in the cost table);
- per iterative method: work_equiv, wall, and its flop estimate (src/analysis/flops.step_flops);
- iter/direct: iterative flops / best direct cost at the same (f, tau, seed).
Also counts picks that are not the referee's best. Writes long_edge_summary.{json,md,pdf} into
each run dir.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.flops import step_flops  # noqa: E402
from src.analysis.ordering_summary import _value  # noqa: E402
from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def _ms(x: list[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "n": int(a.size),
    }


def cell_values(
    recs: list[dict[str, Any]], direct_methods: list[str], iter_methods: list[str], vec_flops: float
) -> dict[str, float]:
    """Raw per-(frac, tau, seed) quantities from the step-0 records of one state."""
    by = {r["method"]: r for r in recs}
    out: dict[str, float] = {}
    flops = {m: float(by[m]["chol_factor_flops"]) for m in direct_methods}
    best = min(flops, key=flops.get)
    out["best_direct_flops"] = flops[best]
    out["best_direct_cost"] = _value(by[best], "direct_flops")
    out["best_is_metis"] = float("metis" in best)
    out["direct_wall"] = min(float(by[m]["wall_seconds"]) for m in direct_methods)
    for m, r in by.items():
        if "chol_factor_flops" in r:
            out[f"{m}.chol_factor_flops"] = float(r["chol_factor_flops"])
    for m in iter_methods:
        r = by[m]
        out[f"{m}.work_equiv"] = float(r["work_equiv"])
        out[f"{m}.wall"] = float(r["wall_seconds"])
        out[f"{m}.flops"] = step_flops(r, vec_flops)
        out[f"{m}.iter_over_direct"] = out[f"{m}.flops"] / out["best_direct_cost"]
        out[f"{m}.wall_over_direct"] = out[f"{m}.wall"] / out["direct_wall"]
    out["n_not_best"] = float(sum(not r["is_best"] for r in recs))
    return out


def summarize_dir(run_dir: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    recs = [r for r in load_records(run_dir) if r["step"] == 0]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        groups[(r["graph.long_frac"], r["gp.tau"], r["seed"])].append(r)
    vals = {
        k: cell_values(v, cfg["direct_methods"], cfg["iter_methods"], float(cfg["vec_flops"]))
        for k, v in groups.items()
    }
    rows = []
    fracs = sorted({k[0] for k in vals})
    taus = sorted({k[1] for k in vals}, reverse=True)
    for tau in taus:
        for f in fracs:
            seeds = sorted(s for (ff, tt, s) in vals if ff == f and tt == tau)
            row: dict[str, Any] = {"run": run_dir.name, "n": groups[(f, tau, seeds[0])][0]["n"],
                                   "long_frac": f, "tau": tau, "seeds": seeds}  # fmt: skip
            for key in vals[(f, tau, seeds[0])]:
                raw = [vals[(f, tau, s)][key] for s in seeds]
                row[key] = _ms(raw)
                if key.endswith(("flops", "work_equiv", "wall", "cost")):
                    row[f"{key}/f0"] = _ms(
                        [x / vals[(fracs[0], tau, s)][key] for x, s in zip(raw, seeds, strict=True)]
                    )
            rows.append(row)
    return rows


def _md(rows: list[dict[str, Any]], iter_methods: list[str]) -> str:
    head = ["n", "tau", "frac", "best direct flops /f0", "metis /f0", "mmd /f0", "nd_grid /f0"]
    for m in iter_methods:
        head += [
            f"{m} work /f0",
            f"{m} wall /f0",
            f"{m} flops iter/direct",
            f"{m} wall iter/direct",
        ]
    head.append("not best")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def g(row: dict[str, Any], k: str, fmt: str = "{:.2f}") -> str:
        v = row.get(k)
        return "-" if v is None else fmt.format(v["mean"]) + " ± " + fmt.format(v["std"])

    for r in rows:
        cells = [str(r["n"]), f"{r['tau']:g}", f"{r['long_frac']:g}", g(r, "best_direct_flops/f0"),
                 g(r, "metis.chol_factor_flops/f0"), g(r, "direct_mmd.chol_factor_flops/f0"),
                 g(r, "nd_grid.chol_factor_flops/f0")]  # fmt: skip
        for m in iter_methods:
            cells += [
                g(r, f"{m}.work_equiv/f0"),
                g(r, f"{m}.wall/f0"),
                g(r, f"{m}.iter_over_direct", "{:.3g}"),
                g(r, f"{m}.wall_over_direct", "{:.3g}"),
            ]
        cells.append(f"{int(r['n_not_best']['mean'] * r['n_not_best']['n'])}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _plot(rows: list[dict[str, Any]], iter_methods: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    taus = sorted({r["tau"] for r in rows}, reverse=True)
    for tau, ls in zip(taus, ["-", "--"], strict=False):
        rr = [r for r in rows if r["tau"] == tau]
        x = [r["long_frac"] for r in rr]
        if tau == taus[0]:
            axes[0].plot(
                x,
                [r["best_direct_flops/f0"]["mean"] for r in rr],
                "k" + ls,
                marker="o",
                label="best direct flops",
            )
        for m in iter_methods:
            axes[0].plot(
                x,
                [r[f"{m}.work_equiv/f0"]["mean"] for r in rr],
                ls,
                marker="s",
                label=f"{m} work, tau {tau:g}",
            )
            axes[1].plot(
                x,
                [r[f"{m}.iter_over_direct"]["mean"] for r in rr],
                ls,
                marker="s",
                label=f"{m}, tau {tau:g}",
            )
    axes[0].set(xlabel="long-edge fraction", ylabel="ratio to no long edges", yscale="log")
    axes[1].set(xlabel="long-edge fraction", ylabel="iterative flops / best direct", yscale="log")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle(f"{rows[0]['run']} (n {rows[0]['n']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    for d in cfg["run_dirs"]:
        d = Path(d)
        rows = summarize_dir(d, cfg)
        write_json(d / "long_edge_summary.json", rows)
        (d / "long_edge_summary.md").write_text(_md(rows, cfg["iter_methods"]))
        _plot(rows, cfg["iter_methods"], d / "long_edge_summary.pdf")
        print(f"wrote {d}/long_edge_summary.{{json,md,pdf}}")
