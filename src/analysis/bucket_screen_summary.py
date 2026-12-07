"""Task `bucket_screen_summary`: per run dir, aggregate bucket-screening metrics over seeds.

Writes `bucket_screen_summary.md` and `bucket_screen.pdf` (pruning and solve-count ratio vs
bucket count k, one line per pool size) into each run dir. Ratios < 1 mean screening wins.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLS = ["pruned_oracle", "n_eval", "ratio_rhs", "ratio_solve", "infl_median", "neff_median"]


def load(run_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("metrics*.jsonl")):
        with path.open() as f:
            recs.extend(json.loads(line) for line in f if line.strip())
    return recs


def aggregate(recs: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """(tau, targets, k, pool) -> mean/min/max of COLS over seeds, plus checks."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        groups[(r["gp.tau"], r["targets.kind"], r["k"], r["pool"])].append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        row: dict[str, Any] = {"n_seeds": len({r["seed"] for r in rs})}
        for c in COLS:
            v = np.array([r[c] for r in rs], dtype=float)
            row[c] = (float(v.mean()), float(v.min()), float(v.max()))
        row["violations"] = int(sum(r["violations"] for r in rs))
        row["all_same_pick"] = all(r["same_pick"] for r in rs)
        row["wins_rhs"] = int(sum(r["ratio_rhs"] < 1.0 for r in rs))
        out[key] = row
    return out


def _fmt(t: tuple[float, float, float], p: int = 3) -> str:
    return f"{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]"


def write_md(agg: dict[tuple, dict[str, Any]], path: Path) -> None:
    head = (
        "| tau | targets | k | pool | seeds | pruned (oracle) | evaluated | rhs ratio | wall ratio "
        "| wins (rhs<1) | ub/g median | N_eff median | violations | same pick |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [
        f"| {t} | {tg} | {k} | {P} | {r['n_seeds']} | {_fmt(r['pruned_oracle'])} "
        f"| {_fmt(r['n_eval'], 0)} | {_fmt(r['ratio_rhs'])} | {_fmt(r['ratio_solve'])} "
        f"| {r['wins_rhs']}/{r['n_seeds']} | {_fmt(r['infl_median'], 2)} "
        f"| {_fmt(r['neff_median'], 0)} | {r['violations']} | {r['all_same_pick']} |"
        for (t, tg, k, P), r in agg.items()
    ]
    path.write_text(
        "Mean [min, max] over seeds. rhs ratio = (k + evaluated) / pool; wall ratio = measured "
        "(bucket + evaluated solves) / (all pool solves), same block size.\n\n"
        + head
        + "\n".join(lines)
        + "\n"
    )


def plot(agg: dict[tuple, dict[str, Any]], path: Path) -> None:
    cells = sorted({(t, tg) for t, tg, _, _ in agg})
    fig, axes = plt.subplots(2, len(cells), figsize=(4 * len(cells), 6), squeeze=False)
    for j, (t, tg) in enumerate(cells):
        for P in sorted({P for tt, gg, _, P in agg if (tt, gg) == (t, tg)}):
            ks = sorted(k for tt, gg, k, PP in agg if (tt, gg, PP) == (t, tg, P))
            pr = [agg[(t, tg, k, P)]["pruned_oracle"][0] for k in ks]
            rr = [agg[(t, tg, k, P)]["ratio_rhs"][0] for k in ks]
            axes[0, j].plot(ks, pr, marker="o", label=f"pool {P}")
            axes[1, j].plot(ks, rr, marker="o", label=f"pool {P}")
        axes[0, j].set_title(f"tau {t}, targets {tg}")
        axes[1, j].axhline(1.0, color="gray", lw=0.8)
        for i in range(2):
            axes[i, j].set_xscale("log", base=2)
            axes[i, j].set_xlabel("buckets k")
        axes[0, j].set_ylabel("fraction pruned")
        axes[1, j].set_ylabel("(k + evaluated) / pool")
        axes[1, j].set_yscale("log")
        axes[0, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    for d in cfg["run_dirs"]:
        rd = Path(d)
        agg = aggregate(load(rd))
        write_md(agg, rd / "bucket_screen_summary.md")
        plot(agg, rd / "bucket_screen.pdf")
        print(f"wrote {rd / 'bucket_screen_summary.md'}")
