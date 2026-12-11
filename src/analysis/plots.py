"""Figures for certified-PCG runs. All PDFs go straight into the run dir.

- work_vs_error.pdf: one panel per sweep point; mean matvecs (x) vs mean relative regret (y)
  for the uniform-tolerance and fixed-budget families, with adaptive methods as markers.
- work_by_step.pdf: multi-step runs only; mean work per greedy step (over seeds), one line per
  iterative method, one panel per sweep point (shows the cost of cold vs recycled steps).
- interval_trace.pdf: leading lower/upper bounds and surviving candidates vs matvecs
  (needs a run with save_traces: true and an adaptive method with trace: true).
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FAMILY_STYLE = {
    "uniform_pcg": {"color": "#4C72B0", "marker": "o", "label": "uniform PCG (tol sweep)"},
    "fixed_budget": {"color": "#DD8452", "marker": "s", "label": "fixed budget (k sweep)"},
}
ADAPTIVE_COLORS = ["#2CA02C", "#9467BD", "#8C564B", "#E377C2"]
REGRET_FLOOR = 1e-12  # relative regret of 0 is drawn on this floor of the log axis


def _method_types(cfg: dict[str, Any]) -> dict[str, str]:
    return {m["name"]: m["type"] for m in cfg["methods"]}


def _point_label(rec: dict[str, Any], sweep_keys: list[str]) -> str:
    return ", ".join(f"{k.split('.')[-1]}={rec[k]}" for k in sweep_keys)


def work_vs_error(records: list[dict[str, Any]], cfg: dict[str, Any], out: Path) -> bool:
    sweep_keys = list((cfg.get("sweep") or {}).keys())
    types = _method_types(cfg)
    if not any(t in FAMILY_STYLE or t == "adaptive" for t in types.values()):
        return False  # direct-only runs (e.g. ordering ablation) have no work-error curve
    pts: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["step"] != 0 or r["method"] not in types:
            continue
        pts[_point_label(r, sweep_keys)][r["method"]].append(
            (r.get("work_equiv", r["matvecs"]), r["rel_regret"])
        )
    labels = list(pts)
    ncol = min(3, len(labels))
    nrow = math.ceil(len(labels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, lab in zip(axes.ravel(), labels, strict=False):
        by_method = pts[lab]
        for fam, style in FAMILY_STYLE.items():
            ms = [m for m in by_method if types[m] == fam]
            xy = sorted(
                (np.mean([w for w, _ in by_method[m]]), np.mean([e for _, e in by_method[m]]))
                for m in ms
            )
            if xy:
                x, y = zip(*xy, strict=True)
                ax.plot(x, np.maximum(y, REGRET_FLOOR), marker=style["marker"], ms=4,
                        color=style["color"], label=style["label"])  # fmt: skip
        ads = [m for m in by_method if types[m] == "adaptive"]
        for c, m in zip(ADAPTIVE_COLORS, ads, strict=False):
            w = np.mean([w for w, _ in by_method[m]])
            e = np.mean([e for _, e in by_method[m]])
            ax.plot(w, max(e, REGRET_FLOOR), marker="*", ms=12, color=c, ls="none", label=m)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("work (sparse-matvec equivalents)")
        ax.set_ylabel("relative score regret")
    for ax in axes.ravel()[len(labels) :]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Work vs decision error (mean over seeds; regret 0 drawn at {REGRET_FLOOR:g})")
    fig.tight_layout()
    fig.savefig(out / "work_vs_error.pdf")
    plt.close(fig)
    return True


def work_by_step(records: list[dict[str, Any]], cfg: dict[str, Any], out: Path) -> bool:
    if max(r["step"] for r in records) == 0:
        return False
    sweep_keys = list((cfg.get("sweep") or {}).keys())
    methods = [m["name"] for m in cfg["methods"] if m["type"] not in ("direct", "woodbury_direct")]
    # label -> method -> step -> [work over seeds]
    acc: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in records:
        if r["method"] in methods:
            acc[_point_label(r, sweep_keys)][r["method"]][r["step"]].append(r["work_equiv"])
    labels = list(acc)
    ncol = min(4, len(labels))
    nrow = math.ceil(len(labels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, lab in zip(axes.ravel(), labels, strict=False):
        for m in methods:
            steps = sorted(acc[lab][m])
            ls = "-" if m.startswith("rec_") else "--"
            ax.plot(steps, [np.mean(acc[lab][m][s]) for s in steps], ls=ls, marker=".", label=m)
        ax.set_yscale("log")
        ax.set_title(lab or "all", fontsize=9)
        ax.set_xlabel("greedy step")
        ax.set_ylabel("work (sparse-matvec equivalents)")
    for ax in axes.ravel()[len(labels) :]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=6)
    fig.suptitle("Work per greedy step (mean over seeds)")
    fig.tight_layout()
    fig.savefig(out / "work_by_step.pdf")
    plt.close(fig)
    return True


def interval_trace(records: list[dict[str, Any]], cfg: dict[str, Any], out: Path) -> bool:
    sweep_keys = list((cfg.get("sweep") or {}).keys())
    traced = [r for r in records if r.get("trace")]
    if not traced:
        return False
    fig, axes = plt.subplots(2, len(traced), figsize=(4.2 * len(traced), 6), squeeze=False)
    for j, r in enumerate(traced):
        t = r["trace"]
        w = [s["matvecs"] for s in t]
        ax = axes[0, j]
        ax.plot(w, [s["lo_best"] for s in t], label="lower bound, leader")
        ax.plot(w, [s["hi_best"] for s in t], label="upper bound, leader")
        ax.plot(w, [s["max_hi_other"] for s in t], label="max upper bound, others")
        ax.set_yscale("log")
        ax.set_title(_point_label(r, sweep_keys) + f" ({r['status']})", fontsize=9)
        ax.set_xlabel("sparse matvecs")
        ax.set_ylabel("score")
        axes[1, j].plot(w, [s["n_active"] for s in t], color="k")
        axes[1, j].set_xlabel("sparse matvecs")
        axes[1, j].set_ylabel("surviving candidates")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "interval_trace.pdf")
    plt.close(fig)
    return True
