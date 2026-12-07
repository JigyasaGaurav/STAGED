"""Task `heldout_summary` (043): greedy vs random designs on held-out real temperatures.

Per (tau, budget) and split (seed): ratio greedy test MSE / mean random test MSE (H1 counts splits
with ratio <= `h1_ratio`), the empirical reduction base - greedy against the model's predicted
reduction (H2 counts splits within a factor `h2_factor`), and the model's predicted base MSE
against the empirical one (calibration). Writes heldout_summary.{json,md} and a PDF of the ratios.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import write_json


def load_rows(run_dir: Path) -> list[dict[str, Any]]:
    with (run_dir / "metrics.jsonl").open() as f:
        return [json.loads(line) for line in f]


def per_split(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tau, seed in sorted({(r["tau"], r["seed"]) for r in recs}):
        rs = [r for r in recs if r["tau"] == tau and r["seed"] == seed]
        base = next(r for r in rs if r["design"] == "base")
        for k in sorted({r["budget"] for r in rs if r["design"] == "greedy"}):
            g = next(r for r in rs if r["design"] == "greedy" and r["budget"] == k)
            rnd = [r for r in rs if r["design"] == "random" and r["budget"] == k]
            rnd_mse = np.array([r["mse_test"] for r in rnd])  # (n_random,)
            out.append({
                "tau": tau, "seed": seed, "budget": k,
                "mse_base": base["mse_test"], "mse_greedy": g["mse_test"],
                "mse_random_mean": float(rnd_mse.mean()),
                "ratio_greedy_random": float(g["mse_test"] / rnd_mse.mean()),
                "frac_random_beating_greedy": float(np.mean(rnd_mse < g["mse_test"])),
                "emp_red_greedy": base["mse_test"] - g["mse_test"],
                "pred_red_greedy": base["pred_mse"] - g["pred_mse"],
                "emp_red_random": float(base["mse_test"] - rnd_mse.mean()),
                "pred_red_random": float(base["pred_mse"] - np.mean([r["pred_mse"] for r in rnd])),
                "pred_mse_base": base["pred_mse"],
                "ratio_greedy_random_train": float(g["mse_train"]
                                                   / np.mean([r["mse_train"] for r in rnd])),
                # 139: per-season base calibration, only for runs that logged season fields
                **{f"cal_base_{sn}": base[f"mse_test_{sn}"] / base[f"pred_mse_{sn}"]
                   for sn in ("djf", "jja") if f"mse_test_{sn}" in base},
            })  # fmt: skip
    return out


def aggregate(
    rows: list[dict[str, Any]], h1_ratio: float, h2_factor: float
) -> list[dict[str, Any]]:
    agg = []
    for tau, k in sorted({(r["tau"], r["budget"]) for r in rows}):
        rs = [r for r in rows if r["tau"] == tau and r["budget"] == k]
        ratio = np.array([r["ratio_greedy_random"] for r in rs])
        cal = np.array([r["emp_red_greedy"] / r["pred_red_greedy"] for r in rs])
        agg.append({
            "tau": tau, "budget": k, "n_splits": len(rs),
            "ratio_mean": float(ratio.mean()),
            "ratio_std": float(ratio.std(ddof=1)) if len(rs) > 1 else 0.0,
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
            "h1_splits": int(np.sum(ratio <= h1_ratio)),
            "emp_over_pred_red": [float(c) for c in cal],
            "h2_splits": int(np.sum((cal >= 1 / h2_factor) & (cal <= h2_factor))),
            "base_emp_over_pred": float(np.mean([r["mse_base"] / r["pred_mse_base"] for r in rs])),
            "frac_random_beating_greedy_mean": float(np.mean([r["frac_random_beating_greedy"]
                                                              for r in rs])),
            "ratio_train_mean": float(np.mean([r["ratio_greedy_random_train"] for r in rs])),
        })  # fmt: skip
    return agg


def plot(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted({(r["tau"], r["budget"]) for r in rows})
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for x, key in enumerate(keys):
        v = [r["ratio_greedy_random"] for r in rows if (r["tau"], r["budget"]) == key]
        ax.scatter(np.full(len(v), x), v, color="#2a6fb0", s=18)
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set_xticks(range(len(keys)), [f"tau {t}\nk {k}" for t, k in keys])
    ax.set_ylabel("test MSE greedy / random mean")
    ax.set_title("Held-out 2024 TMAX anomalies, one dot per split", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    run_dir = Path(cfg["run_dir"])
    rows = per_split(load_rows(run_dir))
    agg = aggregate(rows, float(cfg.get("h1_ratio", 0.9)), float(cfg.get("h2_factor", 2.0)))
    out = Path(cfg.get("out_dir") or run_dir)
    write_json(out / "heldout_summary.json", {"per_split": rows, "aggregate": agg})
    lines = ["| tau | k | splits | greedy/random MSE mean +/- std [min, max] | H1 splits | "
             "emp/pred reduction per split | H2 splits | base emp/pred MSE | P(random < greedy) | "
             "train-year ratio |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in agg:
        lines.append(
            f"| {a['tau']} | {a['budget']} | {a['n_splits']} | {a['ratio_mean']:.3f} +/- "
            f"{a['ratio_std']:.3f} [{a['ratio_min']:.3f}, {a['ratio_max']:.3f}] | "
            f"{a['h1_splits']} | "
            f"{', '.join(f'{c:.2f}' for c in a['emp_over_pred_red'])} | {a['h2_splits']} | "
            f"{a['base_emp_over_pred']:.2f} | {a['frac_random_beating_greedy_mean']:.2f} | "
            f"{a['ratio_train_mean']:.3f} |"
        )
    (out / "heldout_summary.md").write_text("\n".join(lines) + "\n")
    plot(rows, out / "heldout_ratios.pdf")
    print("\n".join(lines))
