"""Task `precond_compare`: paired per-seed ratios across preconditioners in `block_cg` runs (059).

Uses the `independent` records only. For each (problem, seed) and each preconditioner p:
total(p) = precond_setup_seconds + wall_seconds. Ratios of `target` vs every other preconditioner
(matvecs, total) and vs the best other one, per seed; counts seeds with total ratio <= `threshold`.
Writes precond_compare.{json,md,pdf} into each run dir.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.block_cg_summary import _ms  # noqa: E402
from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def summarize(records: list[dict[str, Any]], target: str, threshold: float) -> list[dict[str, Any]]:
    """-> one row per (problem, other) with mean/std/min/max of target/other ratios over seeds."""
    by: dict[tuple, dict[str, dict]] = defaultdict(dict)  # (problem, seed) -> precond -> record
    for r in records:
        if r["method"] == "independent":
            by[(r["problem"], r["seed"])][r["precond"]] = r
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (prob, _seed), recs in sorted(by.items()):
        if target not in recs:
            continue
        t = recs[target]
        t_tot = t["precond_setup_seconds"] + t["wall_seconds"]
        others = {k: v for k, v in recs.items() if k != target}
        best = min(
            others, key=lambda k: others[k]["precond_setup_seconds"] + others[k]["wall_seconds"]
        )
        for name, o in [*others.items(), ("best_other", others[best])]:
            a = acc[(prob, name)]
            a["matvec_ratio"].append(t["matvecs"] / o["matvecs"])
            a["total_ratio"].append(t_tot / (o["precond_setup_seconds"] + o["wall_seconds"]))
            a["target_total_s"].append(t_tot)
            a["other_total_s"].append(o["precond_setup_seconds"] + o["wall_seconds"])
            a["other_matvecs"].append(o["matvecs"])
            a["target_matvecs"].append(t["matvecs"])
            a["target_true_rel_max"].append(t["true_rel_max"])
            if name == "best_other":
                a["best_is"].append(best)
    rows = []
    for (prob, name), a in sorted(acc.items()):
        row = {
            "problem": prob,
            "target": target,
            "other": name,
            "n_seeds_le_threshold": int(np.sum(np.asarray(a["total_ratio"]) <= threshold)),
        }
        for k, v in a.items():
            row[k] = sorted(set(v)) if k == "best_is" else _ms(v)
        rows.append(row)
    return rows


def _md(rows: list[dict[str, Any]], threshold: float) -> str:
    out = [
        f"Target `{rows[0]['target']}` vs others (independent PCG; total = setup + solve wall); "
        f"seeds with total ratio <= {threshold} counted.",
        "",
        "| problem | vs | target matvecs | other matvecs | matvec ratio | target total s "
        "| other total s | total ratio mean [min, max] | seeds <= thr |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        vs = r["other"] + (f" ({'/'.join(r['best_is'])})" if "best_is" in r else "")
        tr = r["total_ratio"]
        out.append(
            f"| {r['problem']} | {vs} | {r['target_matvecs']['mean']:.0f} | "
            f"{r['other_matvecs']['mean']:.0f} | {r['matvec_ratio']['mean']:.3f} | "
            f"{r['target_total_s']['mean']:.2f} | {r['other_total_s']['mean']:.2f} | "
            f"{tr['mean']:.3f} [{tr['min']:.3f}, {tr['max']:.3f}] | "
            f"{r['n_seeds_le_threshold']}/{tr['n']} |"
        )
    return "\n".join(out) + "\n"


def _plot(rows: list[dict[str, Any]], path: Path) -> None:
    rows = [r for r in rows if r["other"] != "best_other"]
    probs = sorted({r["problem"] for r in rows})
    others = sorted({r["other"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(probs))
    w = 0.8 / max(len(others), 1)
    for ax, key, lab in [
        (axes[0], "matvec_ratio", "matvecs"),
        (axes[1], "total_ratio", "setup + wall"),
    ]:
        for j, o in enumerate(others):
            vals = [
                next((r[key] for r in rows if r["problem"] == p and r["other"] == o), None)
                for p in probs
            ]
            m = [v["mean"] if v else np.nan for v in vals]
            lo = [v["mean"] - v["min"] if v else 0 for v in vals]
            hi = [v["max"] - v["mean"] if v else 0 for v in vals]
            ax.bar(x + j * w, m, w, yerr=[lo, hi], label=f"vs {o}", capsize=2)
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(x + w * (len(others) - 1) / 2, probs, rotation=20, fontsize=7)
        ax.set_ylabel(f"{rows[0]['target']} / other ({lab})")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    target, thr = str(cfg["target"]), float(cfg["threshold"])
    for d in cfg["run_dirs"]:
        d = Path(d)
        rows = summarize(load_records(d), target, thr)
        write_json(d / "precond_compare.json", rows)
        (d / "precond_compare.md").write_text(_md(rows, thr))
        _plot(rows, d / "precond_compare.pdf")
        print(f"wrote {d}/precond_compare.{{json,md,pdf}}")
