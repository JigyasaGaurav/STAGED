"""Task `global_summary` (031): global-certificate ratios per run dir, budget and tau.

For each run dir of task `global_bound` (one graph setting; tau is a sweep key): median, min,
max over seeds of the exact ratio F_k / U and the certified ratio L_k / U_cert, the fraction of
seeds with a certified ratio >= `threshold`, and pick mismatches (must be 0). Writes
global_summary.{json,md,pdf} into `out_dir` (default: first run dir).
033 additions: if rows carry matvecs_tighten, the path matvec overhead of the tighten phase
mc / (mc - mt); if `baseline_dirs` (same order as run_dirs, e.g. 031 dirs without tightening) is
given, the baseline certified ratio and, paired by seed, the fraction of the exact-certified gap
closed (cert - cert_base) / (exact - cert_base).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.summarize import load_records  # noqa: E402
from src.utils.io import write_json  # noqa: E402


def _stats(v: np.ndarray) -> dict[str, float]:
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def _key(r: dict[str, Any]) -> tuple[float, int, int]:
    return float(r["gp.tau"]), int(r["budget"]), int(r["seed"])


def summarize_dir(
    run_dir: Path, threshold: float, baseline_dir: Path | None = None
) -> list[dict[str, Any]]:
    recs = load_records(run_dir)
    base = {_key(r): r for r in load_records(baseline_dir)} if baseline_dir else {}
    rows = []
    for tau in sorted({float(r["gp.tau"]) for r in recs}):
        for k in sorted({int(r["budget"]) for r in recs}):
            sel = [r for r in recs if float(r["gp.tau"]) == tau and int(r["budget"]) == k]
            e = np.array([r["ratio_exact"] for r in sel])  # (seeds,)
            c = np.array([r["ratio_cert"] for r in sel])
            rows.append({
                "setting": run_dir.name, "tau": tau, "budget": k, "n_seeds": len(sel),
                "ratio_exact": _stats(e), "ratio_cert": _stats(c),
                "frac_cert_ge_threshold": float(np.mean(c >= threshold)),
                "pick_mismatches": int(sum(r["pick_mismatches"] for r in sel)),
            })  # fmt: skip
            if "matvecs_tighten" in sel[0]:
                ov = np.array([r["matvecs_cert"] / (r["matvecs_cert"] - r["matvecs_tighten"])
                               for r in sel])  # fmt: skip
                rows[-1]["matvec_overhead"] = _stats(ov)
            if base:
                b = [base[_key(r)] for r in sel]  # paired by (tau, budget, seed)
                cb = np.array([x["ratio_cert"] for x in b])
                rows[-1]["ratio_cert_baseline"] = _stats(cb)
                rows[-1]["gap_closed"] = _stats((c - cb) / np.maximum(e - cb, 1e-15))
                rows[-1]["exact_max_abs_diff_vs_baseline"] = float(
                    np.max(np.abs(e - np.array([x["ratio_exact"] for x in b])))
                )  # same greedy path, so this must be ~0
    return rows


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    dirs = [Path(d) for d in cfg["run_dirs"]]
    thr = float(cfg.get("threshold", 0.9))
    bdirs = [Path(d) for d in cfg.get("baseline_dirs") or []] or [None] * len(dirs)
    rows = [row for d, b in zip(dirs, bdirs, strict=True) for row in summarize_dir(d, thr, b)]
    out = Path(cfg.get("out_dir") or dirs[0])
    write_json(out / "global_summary.json", {"threshold": thr, "rows": rows})
    lines = ["| setting | tau | k | exact F/U med [min] | certified L/U med [min] | "
             f"frac cert >= {thr} | mismatches |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    if "matvec_overhead" in rows[0]:
        lines[0] += " matvec overhead med |"
        lines[1] += "---|"
    if "gap_closed" in rows[0]:
        lines[0] += " baseline cert med | gap closed med |"
        lines[1] += "---|---|"
    for r in rows:
        e, c = r["ratio_exact"], r["ratio_cert"]
        lines.append(
            f"| {r['setting']} | {r['tau']} | {r['budget']} | {e['median']:.4f} [{e['min']:.4f}] | "
            f"{c['median']:.4f} [{c['min']:.4f}] | {r['frac_cert_ge_threshold']:.1f} | "
            f"{r['pick_mismatches']} |"
            + (f" {r['matvec_overhead']['median']:.3f} |" if "matvec_overhead" in r else "")
            + (f" {r['ratio_cert_baseline']['median']:.4f} | {r['gap_closed']['median']:.2f} |"
               if "gap_closed" in r else "")
        )  # fmt: skip
    (out / "global_summary.md").write_text("\n".join(lines) + "\n")
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    fig, axes = plt.subplots(1, len(settings), figsize=(3.2 * len(settings), 2.8), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), settings, strict=True):
        for tau, ls in ((0.1, "--"), (1.0, "-")):
            sub = [r for r in rows if r["setting"] == s and r["tau"] == tau]
            ks = [r["budget"] for r in sub]
            ax.plot(ks, [r["ratio_exact"]["median"] for r in sub], ls, marker="o", color="C0",
                    label=f"exact, tau {tau}")  # fmt: skip
            ax.plot(ks, [r["ratio_cert"]["median"] for r in sub], ls, marker="s", color="C1",
                    label=f"certified, tau {tau}")  # fmt: skip
            if sub and "ratio_cert_baseline" in sub[0]:
                ax.plot(ks, [r["ratio_cert_baseline"]["median"] for r in sub], ls, marker="^",
                        color="C2", label=f"certified (no tighten), tau {tau}")  # fmt: skip
        ax.axhline(1 - 1 / np.e, color="0.5", lw=0.8, ls=":")
        ax.set_title(s, fontsize=8)
        ax.set_xlabel("budget k")
    np.atleast_1d(axes)[0].set_ylabel("guaranteed fraction of optimum")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "global_summary.pdf")
    print(f"global_summary: {len(rows)} rows -> {out}")
