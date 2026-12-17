"""Task `split_gap_summary` (079): greedy edge over random designs under different station splits.

`runs`: list of {label, run_dir, tau}. Per run and budget k: per-split edge 1 - greedy MSE / mean
random MSE (043 `per_split`), its mean and a t95 interval over splits, the fraction of splits
where greedy wins, the mean target MSEs and the split geometry (pool, existing, hidden counts).
Writes split_gap_summary.{json,md,pdf} into `out_dir`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from src.analysis.heldout_summary import load_rows, per_split
from src.utils.io import write_json


def summarize(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for spec in cfg["runs"]:
        recs = [r for r in load_rows(Path(spec["run_dir"])) if r["tau"] == float(spec["tau"])]
        rows = per_split(recs)
        base = [r for r in recs if r["design"] == "base"]
        geo = {k: float(np.mean([r.get(k, np.nan) for r in base]))
               for k in ("n_pool", "n_obs0", "n_hidden", "radius_km")}  # fmt: skip
        for k in sorted({r["budget"] for r in rows}):
            e = np.array(
                [1.0 - r["ratio_greedy_random"] for r in rows if r["budget"] == k]
            )  # (splits,)
            half = stats.t.ppf(0.975, e.size - 1) * e.std(ddof=1) / np.sqrt(e.size)
            sel = [r for r in rows if r["budget"] == k]
            out.append({"label": spec["label"], "budget": k, "n_splits": int(e.size),
                        "edge_mean": float(e.mean()), "edge_t95": [float(e.mean() - half),
                                                                   float(e.mean() + half)],
                        "frac_greedy_wins": float(np.mean(e > 0)),
                        "mse_base": float(np.mean([r["mse_base"] for r in sel])),
                        "mse_random": float(np.mean([r["mse_random_mean"] for r in sel])),
                        "mse_greedy": float(np.mean([r["mse_greedy"] for r in sel])),
                        **geo})  # fmt: skip
    return out


def plot(res: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted({r["budget"] for r in res})
    fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 3.6), squeeze=False)
    for ax, k in zip(axes[0], budgets, strict=True):
        rs = [r for r in res if r["budget"] == k]
        x = np.arange(len(rs))
        m = np.array([100 * r["edge_mean"] for r in rs])
        lo = m - np.array([100 * r["edge_t95"][0] for r in rs])
        hi = np.array([100 * r["edge_t95"][1] for r in rs]) - m
        ax.errorbar(x, m, yerr=[lo, hi], fmt="o", capsize=3)
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.set_xticks(x, [r["label"] for r in rs], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("greedy edge over random (% MSE)")
        ax.set_title(f"k = {k} (mean, t95 over splits)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    res = summarize(cfg)
    out = Path(cfg["out_dir"])
    write_json(out / "split_gap_summary.json", res)
    plot(res, out / "split_gap_summary.pdf")
    lines = ["| split | k | splits | edge % (t95) | greedy wins | MSE base / random / greedy "
             "| pool / existing / hidden | radius km |", "|" + "---|" * 8]  # fmt: skip
    for r in res:
        lines.append(
            f"| {r['label']} | {r['budget']} | {r['n_splits']} | {100 * r['edge_mean']:.1f} "
            f"[{100 * r['edge_t95'][0]:.1f}, {100 * r['edge_t95'][1]:.1f}] "
            f"| {r['frac_greedy_wins']:.2f} | {r['mse_base']:.2f} / {r['mse_random']:.2f} / "
            f"{r['mse_greedy']:.2f} | {r['n_pool']:.0f} / {r['n_obs0']:.1f} / {r['n_hidden']:.1f} "
            f"| {r['radius_km']:.0f} |"
        )
    (out / "split_gap_summary.md").write_text("\n".join(lines) + "\n")
