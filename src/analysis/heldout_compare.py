"""Task `heldout_compare` (045): paired comparison of GP model variants on held-out temperatures.

Each entry of `runs` is {label, run_dir, tau}: one `heldout_temps` run and the tau key of its rows.
All runs use the same splits (same seeds -> same permutation), so per (seed, budget) the absolute
test MSE of the greedy design, the random designs and the base network is paired across models.
Per model: train nll (panel.json), calibration counts (base emp/pred MSE within `cal_band`, greedy
emp/pred reduction within factor `red_factor`), greedy/random ratio (<= `h_ratio`), and greedy MSE
relative to the `reference` model on the same split. Writes heldout_compare.{json,md} and
heldout_compare.pdf into `out_dir`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.heldout_summary import load_rows, per_split
from src.utils.io import write_json


def model_rows(entry: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(fit dict, per-split rows) for one run entry, restricted to its tau key."""
    rd = Path(entry["run_dir"])
    tau = float(entry["tau"])
    fit = json.loads((rd / "panel.json").read_text())["fits"][str(tau)]
    rows = [r for r in per_split(load_rows(rd)) if r["tau"] == tau]
    return fit, rows


def compare(cfg: dict[str, Any]) -> dict[str, Any]:
    lo, hi = (float(x) for x in cfg["cal_band"])
    fac, h_ratio = float(cfg["red_factor"]), float(cfg["h_ratio"])
    data = {e["label"]: model_rows(e) for e in cfg["runs"]}
    ref = {(r["seed"], r["budget"]): r for r in data[cfg["reference"]][1]}
    models = []
    for label, (fit, rows) in data.items():
        for k in sorted({r["budget"] for r in rows}):
            rk = [r for r in rows if r["budget"] == k]
            cal = np.array([r["mse_base"] / r["pred_mse_base"] for r in rk])  # (n_splits,)
            red = np.array([r["emp_red_greedy"] / r["pred_red_greedy"] for r in rk])
            ratio = np.array([r["ratio_greedy_random"] for r in rk])
            vs_ref = np.array([r["mse_greedy"] / ref[(r["seed"], k)]["mse_greedy"] for r in rk])
            models.append({
                "model": label, "budget": k, "n_splits": len(rk),
                "nll_train": fit["nll_train"], "s": fit["s"], "sigma2": fit["sigma2"],
                "tau": fit.get("tau"), "v_c": fit.get("v_c", 0.0),
                "mse_base": float(np.mean([r["mse_base"] for r in rk])),
                "mse_greedy": float(np.mean([r["mse_greedy"] for r in rk])),
                "mse_random": float(np.mean([r["mse_random_mean"] for r in rk])),
                "base_emp_over_pred": cal.tolist(),
                "cal_splits": int(np.sum((cal >= lo) & (cal <= hi))),
                "red_emp_over_pred": red.tolist(),
                "red_splits": int(np.sum((red >= 1 / fac) & (red <= fac))),
                "ratio_greedy_random": ratio.tolist(), "ratio_mean": float(ratio.mean()),
                "ratio_splits": int(np.sum(ratio <= h_ratio)),
                "greedy_vs_ref": vs_ref.tolist(), "greedy_vs_ref_mean": float(vs_ref.mean()),
            })  # fmt: skip
            for sn in ("djf", "jja"):  # 139 season calibration (absent in pre-139 runs)
                if all(f"cal_base_{sn}" in r for r in rk):
                    cs = np.array([r[f"cal_base_{sn}"] for r in rk])  # (n_splits,)
                    models[-1][f"cal_{sn}"] = cs.tolist()
                    models[-1][f"cal_{sn}_splits"] = int(np.sum((cs >= lo) & (cs <= hi)))
    return {"reference": cfg["reference"], "models": models}


def plot(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted({m["budget"] for m in res["models"]})
    fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 3.6), squeeze=False)
    for ax, k in zip(axes[0], budgets, strict=True):
        ms = [m for m in res["models"] if m["budget"] == k]
        x = np.arange(len(ms))
        bars = [(-0.27, "mse_base", "base (10 existing)"), (0.0, "mse_random", "random k"),
                (0.27, "mse_greedy", "greedy k")]  # fmt: skip
        for off, key, lab in bars:
            ax.bar(x + off, [m[key] for m in ms], width=0.25, label=lab)
        ax.set_xticks(x, [m["model"] for m in ms], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("held-out 2024 target MSE (C$^2$)")
        ax.set_title(f"k = {k} (mean of 5 splits)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    res = compare(cfg)
    out = Path(cfg["out_dir"])
    write_json(out / "heldout_compare.json", res)
    plot(res, out / "heldout_compare.pdf")
    hdr = ("| model | k | nll train | tau | v_c | sigma2 | MSE base / random / greedy "
           "| greedy / random (<= h) | greedy vs ref | base emp/pred (in band) "
           "| red emp/pred (in factor) |")  # fmt: skip
    lines = [f"Reference: {res['reference']}", "", hdr, "|" + "---|" * 11]
    for m in res["models"]:
        lines.append(
            f"| {m['model']} | {m['budget']} | {m['nll_train']:.1f} | {m['tau']:.4g} "
            f"| {m['v_c']:.3g} | {m['sigma2']:.3g} "
            f"| {m['mse_base']:.2f} / {m['mse_random']:.2f} / {m['mse_greedy']:.2f} "
            f"| {m['ratio_mean']:.3f} ({m['ratio_splits']}/{m['n_splits']}) "
            f"| {m['greedy_vs_ref_mean']:.3f} "
            f"| {min(m['base_emp_over_pred']):.2f}-{max(m['base_emp_over_pred']):.2f} "
            f"({m['cal_splits']}/{m['n_splits']}) "
            f"| {min(m['red_emp_over_pred']):.2f}-{max(m['red_emp_over_pred']):.2f} "
            f"({m['red_splits']}/{m['n_splits']}) |"
        )
    seas = [m for m in res["models"] if "cal_djf" in m and "cal_jja" in m]
    if seas:  # 139: base emp/pred per season (winter DJF, summer JJA)
        lines += ["", "| model | k | base emp/pred DJF (in band) | base emp/pred JJA (in band) |",
                  "|" + "---|" * 4]  # fmt: skip
        for m in seas:
            d, j = m["cal_djf"], m["cal_jja"]
            lines.append(
                f"| {m['model']} | {m['budget']} | {min(d):.2f}-{max(d):.2f} "
                f"({m['cal_djf_splits']}/{m['n_splits']}) | {min(j):.2f}-{max(j):.2f} "
                f"({m['cal_jja_splits']}/{m['n_splits']}) |"
            )
    (out / "heldout_compare.md").write_text("\n".join(lines) + "\n")
