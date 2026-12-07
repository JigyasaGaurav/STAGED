"""Task `edge_sensitivity_summary` (068): aggregate `edge_sensitivity` runs.

Config: `run_dirs` (one per panel). Per run dir writes edge_sensitivity_summary.{json,md,pdf} beside
metrics.jsonl: per seed the cold-step gap, eps* and finite-difference error; per (eps, kind) the
share
of splits whose first winner changes, the variance-reduction regret of keeping the original k-set
(mean, max), the mean overlap with the perturbed greedy set and the first-order gap error.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import write_json


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cold = sorted((r for r in rows if r["kind"] == "cold"), key=lambda r: r["seed"])
    pert = [r for r in rows if r["kind"] != "cold"]
    gap0 = {r["seed"]: r["gap"] for r in cold}
    cells = []
    for eps, kind in sorted({(r["eps"], r["kind"]) for r in pert}):
        rs = [r for r in pert if r["eps"] == eps and r["kind"] == kind]
        reg = np.array([r["regret"] for r in rs])  # (n,)
        gerr = np.array(
            [abs(r["pair_gap_exact"] - r["pair_gap_pred"]) / gap0[r["seed"]] for r in rs]
        )
        cells.append({"eps": eps, "kind": kind, "n": len(rs),
                      "winner_changed": float(np.mean([r["winner_changed"] for r in rs])),
                      "regret_mean": float(reg.mean()), "regret_max": float(reg.max()),
                      "regret_le_1pct": float(np.mean(reg <= 0.01)),
                      "overlap_mean": float(np.mean([r["set_overlap"] for r in rs])),
                      "gap_pred_err_rel_max": float(gerr.max())})  # fmt: skip
    keys = ("seed", "best", "second", "gap", "rel_gap", "eps_star", "h_top10_share",
            "fd_rel_err_max", "n_edges")  # fmt: skip
    return {"seeds": [{k: r[k] for k in keys} for r in cold], "cells": cells}


def plot(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for kind, mk in (("adversarial", "o-"), ("random", "s--")):
        cs = [c for c in res["cells"] if c["kind"] == kind]
        e = [100 * c["eps"] for c in cs]
        ax[0].plot(e, [c["winner_changed"] for c in cs], mk, label=kind)
        ax[1].plot(e, [100 * c["regret_mean"] for c in cs], mk, label=kind)
    ax[0].set(
        xlabel="max relative edge-weight change (%)", ylabel="share of splits: winner changes"
    )
    ax[1].set(xlabel="max relative edge-weight change (%)", ylabel="regret of original 10-set (%)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    for rd in map(Path, cfg["run_dirs"]):
        with (rd / "metrics.jsonl").open() as f:
            rows = [json.loads(x) for x in f]
        res = summarize(rows)
        write_json(rd / "edge_sensitivity_summary.json", res)
        plot(res, rd / "edge_sensitivity_summary.pdf")
        lines = [
            "| seed | rel gap | eps* | top-10 edges share of ||h||_1 | fd rel err |",
            "|---|---|---|---|---|",
        ]
        for s in res["seeds"]:
            lines.append(f"| {s['seed']} | {s['rel_gap']:.3g} | {s['eps_star']:.3g} "
                         f"| {s['h_top10_share']:.2f} | {s['fd_rel_err_max']:.1e} |")  # fmt: skip
        hdr = ("| eps | kind | n | winner changed | regret mean / max | regret <= 1% "
               "| overlap (of k) | max |gap err| / gap |")  # fmt: skip
        lines += ["", hdr, "|---|---|---|---|---|---|---|---|"]
        for c in res["cells"]:
            lines.append(f"| {c['eps']:g} | {c['kind']} | {c['n']} | {c['winner_changed']:.2f} "
                         f"| {100 * c['regret_mean']:.3f}% / {100 * c['regret_max']:.3f}% "
                         f"| {c['regret_le_1pct']:.2f} | {c['overlap_mean']:.1f} "
                         f"| {c['gap_pred_err_rel_max']:.3g} |")  # fmt: skip
        (rd / "edge_sensitivity_summary.md").write_text("\n".join(lines) + "\n")
