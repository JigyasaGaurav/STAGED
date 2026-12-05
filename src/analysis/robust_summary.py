"""Task `robust_summary` (041): range-robust designs vs the alpha0 design, per state and budget.

Per (n_observed, tau, budget) over seeds and per design (mid, maximin, saturate, tuned): median
(max) of the max value loss over the robust range, the loss at alpha0, the max loss over [0, 1];
the loss floor 1 - U (no k-set does better at the worse endpoint); paired per-seed difference
of the range loss vs `mid`. Writes robust_summary.{json,md} and robust_loss.pdf (median loss vs
priority per design, one panel per state, budget `plot_budget`) into `out_dir` (default run dir).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.priority_summary import _key
from src.analysis.summarize import load_records
from src.utils.io import write_json

DESIGNS = ("mid", "maximin", "saturate", "tuned")


def summarize(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key in sorted({_key(r) for r in recs}):
        sel = [r for r in recs if _key(r) == key]
        row: dict[str, Any] = {"n_observed": key[0], "tau": key[1], "budget": key[2],
                               "n_seeds": len(sel)}  # fmt: skip
        floor = np.array([r["loss_floor"] for r in sel])  # (seeds,)
        row["floor_median"], row["floor_max"] = float(np.median(floor)), float(floor.max())
        mid_range = np.array([r["mid_loss_range"] for r in sel])
        for d in DESIGNS:
            rng_ = np.array([r[f"{d}_loss_range"] for r in sel])  # (seeds,)
            row[f"{d}_range_median"] = float(np.median(rng_))
            row[f"{d}_range_max"] = float(rng_.max())
            row[f"{d}_alpha0_median"] = float(np.median([r[f"{d}_loss_alpha0"] for r in sel]))
            row[f"{d}_all_median"] = float(np.median([r[f"{d}_loss_all"] for r in sel]))
            row[f"{d}_gap_to_floor_median"] = float(np.median(rng_ - floor))
            diff = rng_ - mid_range  # paired over seeds; < 0: better than mid
            row[f"{d}_minus_mid_median"] = float(np.median(diff))
            row[f"{d}_beats_mid"] = int(np.sum(diff < -1e-12))
        rows.append(row)
    return rows


def _plot(recs: list[dict[str, Any]], k: int, ends: list[float], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = [r for r in recs if int(r["budget"]) == k]
    states = sorted({_key(r)[:2] for r in sel})
    grid = np.linspace(0.0, 1.0, len(sel[0]["mid_loss_grid"]))
    fig, axes = plt.subplots(1, len(states), figsize=(3.2 * len(states), 2.8), sharey=True)
    for ax, st in zip(np.atleast_1d(axes), states, strict=True):
        rs = [r for r in sel if _key(r)[:2] == st]
        for d in DESIGNS:
            L = np.array([r[f"{d}_loss_grid"] for r in rs])  # (seeds, g)
            ax.plot(grid, np.median(L, axis=0), label=d)
        ax.axhline(float(np.median([r["loss_floor"] for r in rs])), color="k", ls=":", lw=1,
                   label="floor (any design)")  # fmt: skip
        ax.axvspan(*ends, color="0.9", zorder=0)
        ax.set_title(f"obs {st[0]}, tau {st[1]}, k {k}", fontsize=9)
        ax.set_xlabel("priority a (north weight)")
    np.atleast_1d(axes)[0].set_ylabel("value loss vs greedy at a")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "robust_loss.pdf")
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    recs = load_records(run_dir)
    out = Path(cfg.get("out_dir") or run_dir)
    rows = summarize(recs)
    write_json(out / "robust_summary.json", {"rows": rows})
    head = "| obs | tau | k | floor med (max) | " + " | ".join(
        f"{d}: range loss med (max) / a0 loss / beats mid" for d in DESIGNS) + " |"  # fmt: skip
    lines = [head, "|" + "---|" * (4 + len(DESIGNS))]
    for r in rows:
        cells = [f"{r['n_observed']}", f"{r['tau']}", f"{r['budget']}",
                 f"{r['floor_median']:.3f} ({r['floor_max']:.3f})"]  # fmt: skip
        for d in DESIGNS:
            cells.append(
                f"{r[f'{d}_range_median']:.3f} ({r[f'{d}_range_max']:.3f}) / "
                f"{r[f'{d}_alpha0_median']:.3f} / {r[f'{d}_beats_mid']}/{r['n_seeds']}"
            )
        lines.append("| " + " | ".join(cells) + " |")
    (out / "robust_summary.md").write_text("\n".join(lines) + "\n")
    _plot(recs, int(cfg.get("plot_budget", 10)), list(recs[0]["robust_range"]), out)
