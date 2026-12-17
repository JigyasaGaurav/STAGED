"""Task `block_bootstrap` (170, Codex 12-07e idea 2): uncertainty of the held-out greedy edge
under correlated days.

Input: `heldout_temps` run dirs written with `save_daily: true` (daily_tau<t>_seed<s>.npz: per
design, per test day, the sum of squared target errors and the target count). Per run dir and
budget k, splits are aggregated by date first (they share the days):
    SSE_g(t) = sum_s sse_greedy[s, t],  SSE_r(t) = sum_s mean_rep sse_random[s, rep, t],
    R = 1 - sum_t SSE_g(t) / sum_t SSE_r(t)   (relative MSE reduction; counts are identical).
Moving-block bootstrap within seasons (DJF/MAM/JJA/SON of the test year, so each season keeps
its weight): per season of T_s days, ceil(T_s / L) blocks of L consecutive season days (circular
within the season), truncated to T_s. R is recomputed in every replicate (ratio of sums, paired:
greedy and random use the same resampled days). L = 1 is the IID bootstrap (diagnostic).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import write_json

SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def block_indices(groups: list[np.ndarray], L: int, rng: np.random.Generator) -> np.ndarray:
    """One season-stratified moving-block resample of day indices (sum of group sizes,)."""
    out = []
    for g in groups:  # g: ordered day indices of one season
        n = g.size
        starts = rng.integers(0, n, size=-(-n // L))  # ceil(n / L) blocks
        idx = (starts[:, None] + np.arange(L)[None, :]) % n  # (blocks, L) circular in season
        out.append(g[idx.ravel()[:n]])
    return np.concatenate(out)


def paired_series(npz_paths: list[Path], k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Date-aggregated SSE of greedy and mean-random designs at budget k, plus the dates."""
    sse_g, sse_r, dates = 0.0, 0.0, None
    for p in npz_paths:
        z = np.load(p)
        lab = [str(x).split("|") for x in z["label"]]
        g = [i for i, (d, b, _) in enumerate(lab) if d == "greedy" and int(b) == k]
        r = [i for i, (d, b, _) in enumerate(lab) if d == "random" and int(b) == k]
        if len(g) != 1 or not r:
            raise ValueError(f"{p}: need one greedy and >= 1 random design at k {k}")
        sse_g = sse_g + z["sse"][g[0]]  # (days,)
        sse_r = sse_r + z["sse"][r].mean(axis=0)  # (days,)
        if dates is None:
            dates = z["dates"]
        elif not np.array_equal(dates, z["dates"]):
            raise ValueError("splits must share the test days")
    return np.asarray(sse_g), np.asarray(sse_r), np.asarray(dates)


def lag1(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of a series (days,)."""
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def bootstrap(
    sse_g: np.ndarray,
    sse_r: np.ndarray,
    dates: np.ndarray,
    blocks: list[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Point R, and per block length the bootstrap SE and 95% percentile interval of R."""
    months = np.array([int(str(d)[5:7]) for d in dates])
    season = np.array([SEASON[m] for m in months])
    groups = [np.flatnonzero(season == s) for s in range(4) if np.any(season == s)]
    R = 1.0 - sse_g.sum() / sse_r.sum()
    out: dict[str, Any] = {"R": float(R), "days": int(dates.size),
                           "lag1_diff": lag1(sse_r - sse_g), "per_block": {}}  # fmt: skip
    for L in blocks:
        rng = np.random.default_rng(seed)  # same seed per L: differences come from L only
        Rb = np.empty(n_boot)
        for b in range(n_boot):
            idx = block_indices(groups, L, rng)
            Rb[b] = 1.0 - sse_g[idx].sum() / sse_r[idx].sum()
        lo, hi = np.percentile(Rb, [2.5, 97.5])
        out["per_block"][str(L)] = {"se": float(Rb.std(ddof=1)), "lo": float(lo), "hi": float(hi),
                                    "excludes_zero": bool(lo > 0)}  # fmt: skip
    return out


def sp_txt(b: dict[str, Any]) -> str:
    """Per-split R in % and their std, for the table."""
    vals = b["R_per_split"]
    per = ", ".join(f"{100 * x:.1f}" for x in vals) if len(vals) <= 5 else ""
    txt = f"{per} (mean {100 * b['R_split_mean']:.1f}, std {100 * b['R_split_std']:.1f}"
    if "R_split_t95" in b:
        lo, hi = b["R_split_t95"]
        txt += f", t95 [{100 * lo:.1f}, {100 * hi:.1f}]"
    return txt + ")"


def plot(res: list[dict[str, Any]], blocks: list[int], k: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    colors = ["#7f7f7f", "#1f5fa8", "#c2571a", "#2e8b57"]
    for p_i, r in enumerate(res):
        b = r["by_budget"][str(k)]
        for j, L in enumerate(blocks):
            pb = b["per_block"][str(L)]
            x = p_i + (j - (len(blocks) - 1) / 2) * 0.15
            err = [[100 * (b["R"] - pb["lo"])], [100 * (pb["hi"] - b["R"])]]
            name = "IID (L 1)" if L == 1 else f"block L {L}"
            ax.errorbar(x, 100 * b["R"], yerr=err, fmt="o", color=colors[j % len(colors)], ms=4,
                        capsize=2, label=name if p_i == 0 else None)  # fmt: skip
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axhline(2, color="0.4", ls="--", lw=0.8, label="H1 2%")
    ax.set_xticks(range(len(res)), [r["label"] for r in res], fontsize=8)
    ax.set_ylabel(f"MSE reduction vs random, k {k} (%)")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    blocks = [int(b) for b in cfg.get("blocks", [1, 7, 14, 28])]
    budgets = [int(b) for b in cfg.get("budgets", [5, 10])]
    n_boot, seed = int(cfg.get("n_boot", 2000)), int(cfg.get("seed", 3407))
    res = []
    for item in cfg["runs"]:
        rd = Path(item["run_dir"])
        paths = sorted(rd.glob("daily_tau*_seed*.npz"))
        r = {"run_dir": str(rd), "label": item["label"], "n_splits": len(paths), "by_budget": {}}
        for k in budgets:
            sse_g, sse_r, dates = paired_series(paths, k)
            b = bootstrap(sse_g, sse_r, dates, blocks, n_boot, seed)
            # split-to-split spread (station sampling), which day resampling does not cover
            per = [1.0 - g.sum() / q.sum() for g, q, _ in (paired_series([p], k) for p in paths)]
            b["R_per_split"] = [float(x) for x in per]
            b["R_split_std"] = float(np.std(per, ddof=1)) if len(per) > 1 else 0.0
            b["R_split_mean"] = float(np.mean(per))
            if len(per) > 1:  # t-interval of the mean per-split R (splits independent)
                from scipy.stats import t as student_t

                half = student_t.ppf(0.975, len(per) - 1) * b["R_split_std"] / np.sqrt(len(per))
                b["R_split_t95"] = [b["R_split_mean"] - half, b["R_split_mean"] + half]
            r["by_budget"][str(k)] = b
        write_json(rd / "block_bootstrap.json", r)
        res.append(r)
    out = Path(cfg["out_dir"])
    write_json(out / "block_bootstrap_summary.json", res)
    plot(res, blocks, max(budgets), out / "block_bootstrap_summary.pdf")
    lines = ["| panel | k | splits | days | R | R per split | lag-1 of d_t | "
             + " | ".join(f"L {L}: 95% CI (SE)" for L in blocks) + " |",
             "|" + "---|" * (7 + len(blocks))]  # fmt: skip
    for r in res:
        for k in budgets:
            b = r["by_budget"][str(k)]
            pbs = [b["per_block"][str(L)] for L in blocks]
            cis = " | ".join(f"[{100 * q['lo']:.1f}, {100 * q['hi']:.1f}]% ({100 * q['se']:.2f})"
                             for q in pbs)  # fmt: skip
            lines.append(f"| {r['label']} | {k} | {r['n_splits']} | {b['days']} "
                         f"| {100 * b['R']:.2f}% | {sp_txt(b)} | {b['lag1_diff']:.2f} "
                         f"| {cis} |")  # fmt: skip
    text = "\n".join(lines) + "\n"
    (out / "block_bootstrap_summary.md").write_text(text)
    print(text)
    print(json.dumps({r["label"]: {k: v["R"] for k, v in r["by_budget"].items()} for r in res}))
