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
        if cfg.get("mode", "cold") == "greedy":
            write_greedy_md(greedy_totals(load(rd)), rd / "bucket_greedy_summary.md")
            print(f"wrote {rd / 'bucket_greedy_summary.md'}")
            continue
        recs = load(rd)
        fixed = [r for r in recs if isinstance(r["k"], int)]
        auto = [r for r in recs if not isinstance(r["k"], int)]
        agg = aggregate(fixed)
        write_md(agg, rd / "bucket_screen_summary.md")
        plot(agg, rd / "bucket_screen.pdf")
        print(f"wrote {rd / 'bucket_screen_summary.md'}")
        if auto:
            write_auto_md(auto_vs_oracle(auto, fixed), rd / "bucket_auto_summary.md")
            print(f"wrote {rd / 'bucket_auto_summary.md'}")


def greedy_totals(recs: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Per seed totals over greedy steps (062): solve-count and wall ratios, checks."""
    by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by[r["seed"]].append(r)
    out = {}
    for seed, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["step"])
        k = rs[0]["k"]
        solves = k + sum(r["n_eval"] + r.get("refine_solves", 0) for r in rs)
        plain = sum(r["pool"] for r in rs)
        out[seed] = {
            "steps": len(rs),
            "rhs_ratio": solves / plain,
            "wall_ratio": sum(
                r["bucket0_seconds"] + r["screened_seconds"] + r.get("refine_seconds", 0.0)
                for r in rs
            )
            / sum(r["unscreened_seconds"] for r in rs),
            "eval_per_step": [r["n_eval"] for r in rs],
            "k_final": rs[-1]["k"] + rs[-1].get("refine_solves", 0),
            "violations": int(sum(r["violations"] for r in rs)),
            "all_same_pick": all(r["same_pick"] for r in rs),
            "drift": max(r.get("carry_drift_max_rel", 0.0) for r in rs),
        }
    return out


def write_greedy_md(tot: dict[int, dict[str, Any]], path: Path) -> None:
    rows = [
        f"| {s} | {t['steps']} | {t['rhs_ratio']:.3f} | {t['wall_ratio']:.3f} | "
        f"{' '.join(map(str, t['eval_per_step']))} | {t['k_final']} | {t['violations']} "
        f"| {t['all_same_pick']} "
        f"| {t['drift']:.1e} |"
        for s, t in tot.items()
    ]
    r = np.array([t["rhs_ratio"] for t in tot.values()])
    path.write_text(
        "Totals over greedy steps. rhs ratio = (k + sum evaluated) / (sum pool sizes); "
        "wall ratio = (bucket solves + screened steps) / (unscreened steps); "
        "factor time excluded (same for both).\n\n"
        "| seed | steps | rhs ratio | wall ratio | evaluated per step | k final | violations "
        "| same picks | carried-Z drift |\n|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows)
        + f"\n\nrhs ratio mean {r.mean():.3f} [min {r.min():.3f}, max {r.max():.3f}]"
        + f" over {r.size} seeds\n"
    )


def auto_vs_oracle(
    auto: list[dict[str, Any]], fixed: list[dict[str, Any]]
) -> dict[tuple, dict[str, Any]]:
    """(tau, targets, pool, rule) -> auto rhs ratio per seed vs the best fixed k (queue 145).

    Oracle = the fixed k with the lowest mean rhs ratio over seeds in that cell (chosen with
    hindsight), floored at 1.0 (plain evaluation is always available).
    """
    fx: dict[tuple, dict[int, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in fixed:
        fx[(r["gp.tau"], r["targets.kind"], r["pool"])][r["k"]][r["seed"]] = r["ratio_rhs"]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in auto:
        groups[(r["gp.tau"], r["targets.kind"], r["pool"], r["k"])].append(r)
    out = {}
    for (t, tg, P, rule), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        cell = fx.get((t, tg, P), {})
        k_or = min(cell, key=lambda k: np.mean(list(cell[k].values()))) if cell else None
        oracle = [min(1.0, cell[k_or][r["seed"]]) if k_or else 1.0 for r in rs]
        rhs = [r["ratio_rhs"] for r in rs]
        out[(t, tg, P, rule)] = {
            "seeds": [r["seed"] for r in rs], "k_chosen": [r["k_chosen"] for r in rs],
            "rhs": rhs, "wall": [r["ratio_solve"] for r in rs], "oracle_k": k_or,
            "oracle": oracle, "vs_oracle": [a / o for a, o in zip(rhs, oracle, strict=True)],
            "violations": int(sum(r["violations"] for r in rs)),
            "all_same_pick": all(r["same_pick"] for r in rs),
        }  # fmt: skip
    return out


def write_auto_md(rows: dict[tuple, dict[str, Any]], path: Path) -> None:
    def f(v: list[float]) -> str:
        return " ".join(f"{x:.3f}" for x in v)

    body = [
        f"| {t} | {tg} | {P} | {rule} | {' '.join(map(str, r['k_chosen']))} | {f(r['rhs'])} "
        f"| {f(r['wall'])} | {r['oracle_k']} | {f(r['oracle'])} | {f(r['vs_oracle'])} "
        f"| {r['violations']} | {r['all_same_pick']} |"
        for (t, tg, P, rule), r in rows.items()
    ]
    stats = []
    for rule in sorted({k[3] for k in rows}):
        rr = [r for k, r in rows.items() if k[3] == rule]
        allr = np.array([x for r in rr for x in r["rhs"]])
        vso = np.array([x for r in rr for x in r["vs_oracle"]])
        stats.append(
            f"{rule}: max rhs ratio {allr.max():.3f}; auto/oracle max {vso.max():.3f}, "
            f"median {np.median(vso):.3f} over {vso.size} (cell, seed) pairs"
        )
    path.write_text(
        "Auto bucket count (queue 145). Per seed values. rhs ratio = (pilot + k + evaluated) / "
        "pool; wall = measured (pilot + buckets + evaluated) / all pool solves. Oracle = best "
        "fixed k by mean rhs ratio in the cell (hindsight), floored at 1.0. k 0 = skipped.\n\n"
        "| tau | targets | pool | rule | k chosen | rhs ratio | wall ratio | oracle k "
        "| oracle rhs | auto / oracle | violations | same pick |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(body)
        + "\n\n"
        + "\n".join(f"- {x}" for x in stats)
        + "\n"
    )
