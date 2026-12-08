"""Task `selinv_summary` (069): per-size table + plot of `selinv_screen` runs.

Config: `run_dirs` (one per graph size) and `out_dir` (where selinv_summary.{md,json,pdf} go:
the largest run's dir). Per run: n, pool, nnz(L), selinv flops, direct and selinv wall (mean, range
over seeds), ratio, contenders, winner agreement and bound violations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import write_json


def summarize(run_dirs: list[str]) -> list[dict[str, Any]]:
    out = []
    for rd in run_dirs:
        rows = sorted(greedy_rows(Path(rd)), key=lambda r: r["seed"])  # any metrics*.jsonl shard
        ratio = np.array([r["ratio_selinv_direct"] for r in rows])  # (seeds,)
        out.append({"run_dir": rd, "n": rows[0]["n"], "pool": rows[0]["pool"],
                    "n_seeds": len(rows), "nnz_L": rows[0]["nnz_L"],
                    "selinv_flops": rows[0]["selinv_flops"],
                    "t_direct": [r["t_direct"] for r in rows],
                    "t_selinv_total": [r["t_selinv_total"] for r in rows],
                    "t_selinv3": [r["t_selinv3"] for r in rows],
                    "ratio": ratio.tolist(), "ratio_mean": float(ratio.mean()),
                    "contenders": [r["contenders"] for r in rows],
                    "same_winner": int(sum(r["same_winner"] for r in rows)),
                    "bound_violations": int(sum(r["bound_violations"] for r in rows)),
                    "diag_max_abs_err": max(r["diag_max_abs_err"] for r in rows),
                    "rel_gap_top2": [r["rel_gap_top2"] for r in rows]})  # fmt: skip
    return sorted(out, key=lambda r: r["n"])


def plot(res: list[dict[str, Any]], path: Path, xlabel: str = "stations n") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.4))
    n = [r["n"] for r in res]
    ax.plot(n, [np.mean(r["t_direct"]) for r in res], "o-", label="direct: one solve per candidate")
    ax.plot(
        n, [np.mean(r["t_selinv_total"]) for r in res], "s-", label="3 LDL' + selinv + contenders"
    )
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel="cold-step wall (s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def greedy_rows(run_dir: Path) -> list[dict[str, Any]]:
    """All `selinv_greedy` records of a run dir (any metrics*.jsonl shard)."""
    rows: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("metrics*.jsonl")):
        with path.open() as f:
            rows.extend(json.loads(x) for x in f if x.strip())
    return rows


def greedy_table(rows: list[dict[str, Any]]) -> str:
    """Per seed: total wall per method, ratios, contenders per step, checks (071)."""
    by: dict[int, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["seed"], {})[r["method"]] = r
    lines = [
        "| seed | n | fresh s | carried s | selinv s | selinv/carried | selinv/fresh "
        "| carried/fresh | contenders per step | evaluated per step | selinv cold s "
        "| same picks | viol | carried drift |",
        "|" + "---|" * 14,
    ]
    rat = []
    for seed, m in sorted(by.items()):
        f, c, s = m["direct_fresh"], m["direct_carried"], m["selinv_carried"]
        rat.append((s["ratio_vs_carried"], s["ratio_vs_fresh"], c["ratio_vs_fresh"]))
        lines.append(
            f"| {seed} | {f['n']} | {f['total_seconds']:.2f} | {c['total_seconds']:.2f} "
            f"| {s['total_seconds']:.2f} | {s['ratio_vs_carried']:.3f} | {s['ratio_vs_fresh']:.3f} "
            f"| {c['ratio_vs_fresh']:.3f} | {' '.join(map(str, s['contenders']))} "
            f"| {' '.join(map(str, s.get('evaluated', s['contenders'])))} "  # 071 rule: all
            f"| {s['t_cold_selinv']:.2f} "
            f"| {c['same_picks'] and s['same_picks']} | {s['bound_violations']} "
            f"| {c['carried_q_max_rel_drift']:.1e} |"
        )
    a = np.array(rat)  # (seeds, 3)
    lines.append(
        f"\nmean selinv/carried {a[:, 0].mean():.3f}, selinv/fresh {a[:, 1].mean():.3f}, "
        f"carried/fresh {a[:, 2].mean():.3f} over {len(rat)} seeds"
    )
    return "\n".join(lines) + "\n"


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    if cfg.get("mode") == "greedy":
        for rd in cfg["run_dirs"]:
            (Path(rd) / "selinv_greedy_summary.md").write_text(greedy_table(greedy_rows(Path(rd))))
            print(f"wrote {rd}/selinv_greedy_summary.md")
        return
    res = summarize(cfg["run_dirs"])
    out = Path(cfg["out_dir"])
    write_json(out / "selinv_summary.json", res)
    plot(res, out / "selinv_summary.pdf", str(cfg.get("xlabel", "stations n")))
    hdr = ("| n | pool | nnz(L) | selinv flops (1 sweep) | direct s | selinv path s "
           "| ratio (per seed) | contenders | same winner | bound viol |")  # fmt: skip
    lines = [hdr, "|" + "---|" * 10]
    for r in res:
        rs = ", ".join(f"{x:.3f}" for x in r["ratio"])
        lines.append(f"| {r['n']} | {r['pool']} | {r['nnz_L']} | {r['selinv_flops']:.3g} "
                     f"| {np.mean(r['t_direct']):.2f} | {np.mean(r['t_selinv_total']):.2f} "
                     f"| {rs} | {r['contenders']} | {r['same_winner']}/{r['n_seeds']} "
                     f"| {r['bound_violations']} |")  # fmt: skip
    (out / "selinv_summary.md").write_text("\n".join(lines) + "\n")
