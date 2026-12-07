"""Task `block_cg_summary`: paired per-seed ratios of coupled block PCG vs independent PCG (057).

For each run dir, groups the `block_cg` records by (problem, precond, method) and divides each
record's matvecs, preconditioner applies and wall by the same seed's `independent` record.
Counts seeds meeting `matvec_threshold` / `wall_threshold`. Writes block_cg_summary.{json,md,pdf}
into each run dir.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def _ms(x: list[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}  # fmt: skip


def summarize(recs: list[dict[str, Any]], mv_thr: float, wall_thr: float) -> list[dict[str, Any]]:
    """One row per (problem, precond, method) with paired ratios to `independent`."""
    by: dict[tuple, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        by[(r["problem"], r["precond"])][r["method"]][r["seed"]] = r
    rows = []
    for (prob, pc), meths in by.items():
        ind = meths["independent"]
        for m, per in sorted(meths.items(), key=lambda kv: (kv[0] != "independent", kv[0])):
            seeds = sorted(set(per) & set(ind))
            mv = [per[s]["matvecs"] / ind[s]["matvecs"] for s in seeds]
            wl = [per[s]["wall_seconds"] / ind[s]["wall_seconds"] for s in seeds]
            rows.append({
                "problem": prob, "precond": pc, "method": m, "seeds": seeds,
                "matvecs": _ms([per[s]["matvecs"] for s in seeds]),
                "wall": _ms([per[s]["wall_seconds"] for s in seeds]),
                "iters_max": _ms([per[s]["iters_max"] for s in seeds]),
                "matvec_ratio": _ms(mv), "wall_ratio": _ms(wl),
                "matvec_wins": int(sum(x <= mv_thr for x in mv)),
                "wall_wins": int(sum(x <= wall_thr for x in wl)),
                "true_rel_max": max(per[s]["true_rel_max"] for s in seeds),
                "not_converged": sum(per[s]["not_converged"] for s in seeds),
            })  # fmt: skip
    return rows


def _md(rows: list[dict[str, Any]], mv_thr: float, wall_thr: float) -> str:
    head = ("| problem | precond | method | matvecs | wall s | iters_max | matvec ratio "
            f"(<= {mv_thr}) | wall ratio (<= {wall_thr}) | max true rel res |")  # fmt: skip
    lines = [head, "|---" * 9 + "|"]
    for r in rows:
        mr, wr = r["matvec_ratio"], r["wall_ratio"]
        lines.append(
            f"| {r['problem']} | {r['precond']} | {r['method']} | {r['matvecs']['mean']:.0f} | "
            f"{r['wall']['mean']:.2f} | {r['iters_max']['mean']:.0f} | "
            f"{mr['mean']:.3f} [{mr['min']:.3f}, {mr['max']:.3f}] ({r['matvec_wins']}/{mr['n']}) | "
            f"{wr['mean']:.3f} [{wr['min']:.3f}, {wr['max']:.3f}] ({r['wall_wins']}/{wr['n']}) | "
            f"{r['true_rel_max']:.1e} |"
        )
    return "\n".join(lines) + "\n"


def _plot(rows: list[dict[str, Any]], path: Path) -> None:
    cells = sorted({(r["problem"], r["precond"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, key, label in ((axes[0], "matvec_ratio", "matvecs"), (axes[1], "wall_ratio", "wall")):
        for prob, pc in cells:
            rs = [r for r in rows if r["problem"] == prob and r["precond"] == pc]
            rs = sorted(rs, key=lambda r: 1 if r["method"] == "independent" else
                        int(r["method"].split("_b")[-1]))  # fmt: skip
            xs = [
                1 if r["method"] == "independent" else int(r["method"].split("_b")[-1]) for r in rs
            ]
            ax.errorbar(xs, [r[key]["mean"] for r in rs], yerr=[r[key]["std"] for r in rs],
                        marker="o", ms=3, capsize=2, label=f"{prob} {pc}")  # fmt: skip
        ax.axhline(1.0, color="grey", lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("block width (1 = independent PCG)")
        ax.set_ylabel(f"{label} / independent")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    mv_thr, wall_thr = float(cfg["matvec_threshold"]), float(cfg["wall_threshold"])
    for d in cfg["run_dirs"]:
        d = Path(d)
        rows = summarize(load_records(d), mv_thr, wall_thr)
        write_json(d / "block_cg_summary.json", rows)
        (d / "block_cg_summary.md").write_text(_md(rows, mv_thr, wall_thr))
        _plot(rows, d / "block_cg_summary.pdf")
        print(f"wrote {d}/block_cg_summary.{{json,md,pdf}}")
