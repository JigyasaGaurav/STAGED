"""Task `priority_summary` (037): path-stability widths per observation state, tau, budget.

Per (n_observed, tau, budget) over seeds: median / min / max width of the exact alpha interval
on which the greedy path is unchanged, fraction with width >= `threshold`, median single-step
width (each step alone), median relative top-2 gap at the binding steps, and the brute-force
grid checks (all inside-grid paths nominal; grid share with the nominal path).
Writes priority_summary.{json,md} into `out_dir` (default: the run dir).
If the records carry `value_loss_grid` (priority_audit value_regret, 039), also
value_summary.{json,md}
(max value loss of the alpha0 design over a in [mid_lo, mid_hi] and over [0, 1], loss at a = 0 / 1)
and value_loss.pdf (median loss vs a with min-max band, one panel per state, one line per budget).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.summarize import load_records
from src.utils.io import write_json


def _key(r: dict[str, Any]) -> tuple[int, float, int]:
    return int(r["gp.n_observed"]), float(r["gp.tau"]), int(r["budget"])


def summarize(recs: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({_key(r) for r in recs})
    for obs, tau, k in keys:
        sel = [r for r in recs if _key(r) == (obs, tau, k)]
        w = np.array([r["width"] for r in sel])  # (seeds,)
        steps = np.concatenate([r["step_widths"] for r in sel])  # (seeds * k,)
        gaps = [min(r["gap_at_bind_lo"], r["gap_at_bind_hi"]) for r in sel]
        rows.append({
            "n_observed": obs, "tau": tau, "budget": k, "n_seeds": len(sel),
            "width_median": float(np.median(w)), "width_min": float(w.min()),
            "width_max": float(w.max()), "frac_width_ge_threshold": float(np.mean(w >= threshold)),
            "step_width_median": float(np.median(steps)),
            "bind_gap_median": float(np.median(gaps)),
            "grid_inside_ok": all(r.get("grid_inside_ok", True) for r in sel),
            "grid_share_median": float(np.median([r.get("grid_width_same", np.nan) for r in sel])),
        })  # fmt: skip
    return rows


def summarize_values(
    recs: list[dict[str, Any]], mid: tuple[float, float]
) -> tuple[np.ndarray, list[dict[str, Any]], dict[tuple[int, float, int], np.ndarray]]:
    """Value-loss statistics per (obs, tau, budget); also the (seeds, grid) loss arrays."""
    grid = np.linspace(0.0, 1.0, len(recs[0]["value_loss_grid"]))  # (g,)
    inner = (grid >= mid[0] - 1e-12) & (grid <= mid[1] + 1e-12)
    rows, curves = [], {}
    for key in sorted({_key(r) for r in recs}):
        L = np.array([r["value_loss_grid"] for r in recs if _key(r) == key])  # (seeds, g)
        curves[key] = L
        m_in, m_all = L[:, inner].max(axis=1), L.max(axis=1)
        rows.append({
            "n_observed": key[0], "tau": key[1], "budget": key[2], "n_seeds": len(L),
            "max_loss_mid_median": float(np.median(m_in)), "max_loss_mid_max": float(m_in.max()),
            "max_loss_all_median": float(np.median(m_all)), "max_loss_all_max": float(m_all.max()),
            "loss_a0_median": float(np.median(L[:, 0])),
            "loss_a1_median": float(np.median(L[:, -1])),
            "min_loss": float(L.min()),
        })  # fmt: skip
    return grid, rows, curves


def _write_values(recs: list[dict[str, Any]], mid: tuple[float, float], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, rows, curves = summarize_values(recs, mid)
    write_json(out / "value_summary.json", {"mid": list(mid), "rows": rows})
    lines = [f"| obs | tau | k | seeds | max loss a in [{mid[0]}, {mid[1]}] med (max) | "
             "max loss a in [0, 1] med (max) | loss a=0 med | loss a=1 med | min loss |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r['n_observed']} | {r['tau']} | {r['budget']} | {r['n_seeds']} | "
            f"{r['max_loss_mid_median']:.3f} ({r['max_loss_mid_max']:.3f}) | "
            f"{r['max_loss_all_median']:.3f} ({r['max_loss_all_max']:.3f}) | "
            f"{r['loss_a0_median']:.3f} | {r['loss_a1_median']:.3f} | {r['min_loss']:.4f} |"
        )
    (out / "value_summary.md").write_text("\n".join(lines) + "\n")
    states = sorted({k[:2] for k in curves})
    fig, axes = plt.subplots(1, len(states), figsize=(3.2 * len(states), 2.8), sharey=True)
    for ax, st in zip(np.atleast_1d(axes), states, strict=True):
        for key in sorted(k for k in curves if k[:2] == st):
            L = curves[key]  # (seeds, g)
            (ln,) = ax.plot(grid, np.median(L, axis=0), label=f"k={key[2]}")
            ax.fill_between(grid, L.min(axis=0), L.max(axis=0), color=ln.get_color(), alpha=0.2)
        ax.axvspan(*mid, color="0.9", zorder=0)
        ax.set_title(f"obs {st[0]}, tau {st[1]}", fontsize=9)
        ax.set_xlabel("priority a (north weight)")
    np.atleast_1d(axes)[0].set_ylabel("value loss of a=0.5 design")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "value_loss.pdf")
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    thr = float(cfg.get("threshold", 0.2))
    rows = summarize(load_records(run_dir), thr)
    out = Path(cfg.get("out_dir") or run_dir)
    write_json(out / "priority_summary.json", {"threshold": thr, "rows": rows})
    lines = [f"| obs | tau | k | seeds | path width med [min, max] | frac >= {thr} | "
             "single-step width med | rel gap at binding step med | grid inside ok | "
             "grid share med |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r['n_observed']} | {r['tau']} | {r['budget']} | {r['n_seeds']} | "
            f"{r['width_median']:.4f} [{r['width_min']:.4f}, {r['width_max']:.4f}] | "
            f"{r['frac_width_ge_threshold']:.1f} | {r['step_width_median']:.3f} | "
            f"{r['bind_gap_median']:.1e} | {r['grid_inside_ok']} | {r['grid_share_median']:.3f} |"
        )
    (out / "priority_summary.md").write_text("\n".join(lines) + "\n")
    recs = load_records(run_dir)
    if recs and "value_loss_grid" in recs[0]:
        mid = tuple(float(x) for x in cfg.get("value_mid", [0.25, 0.75]))
        _write_values(recs, mid, out)
