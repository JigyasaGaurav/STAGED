"""Task `swap_audit_summary` (074): tables + plot of `swap_audit` runs.

Config: `run_dirs` (one per cell), `out_dir` (combined swap_audit_summary.{md,json,pdf}) and
`eps_rel` (the H1 threshold on max Delta / F). Each run dir also gets its own per-seed table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.selinv_summary import greedy_rows
from src.utils.io import write_json

COLS = ("| seed | n | steps | tau | F | max Delta / F | positive swaps | best swap (out, in) "
        "| local swaps | local gain / F | converged | greedy s | selinv audit s | direct audit s "
        "| audit/greedy | audit contenders | agree | viol "
        "| greedy/OPT >= | best found/OPT >= |")  # fmt: skip


def _row(r: dict[str, Any], tau: float) -> str:
    return (
        f"| {r['seed']} | {r['n']} | {r['steps']} | {tau:g} | {r['F']:.2f} "
        f"| {r['max_delta_rel']:.2e} | {r['n_positive_swaps']}/{r['n_pairs']} "
        f"| {tuple(r['best_swap'])} | {len(r['local_search'])} | {r['local_gain_rel']:.2e} "
        f"| {r['local_search_converged']} | {r['greedy_seconds']:.2f} | {r['selinv_seconds']:.3f} "
        f"| {r['direct_seconds']:.2f} | {r['audit_over_greedy']:.3f} | {r['selinv_contenders']} "
        f"| {r['selinv_agree']} | {r['bound_violations']} | {_lb(r, 'greedy_over_opt_lb')} "
        f"| {_lb(r, 'best_found_over_opt_lb')} |"
    )


def _lb(r: dict[str, Any], key: str) -> str:
    """031 bound ratio if the run logged it (074 runs before the bound was added did not)."""
    return f"{r[key]:.4f}" if key in r else "-"


def cell(rd: Path) -> dict[str, Any]:
    """Per-seed rows of one run dir plus the cell's tau (from cfg.json)."""
    import json

    tau = float(json.loads((rd / "cfg.json").read_text())["problem"]["gp"]["tau"])
    rows = sorted(greedy_rows(rd), key=lambda r: r["seed"])
    return {"run_dir": str(rd), "tau": tau, "rows": rows}


def plot(cells: list[dict[str, Any]], eps_rel: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    labels = []
    for x, c in enumerate(cells):
        r0 = c["rows"][0]
        labels.append(f"n {r0['n'] // 1024}k\nk {r0['steps']}, tau {c['tau']:g}")
        one = [100 * r["max_delta_rel"] for r in c["rows"]]
        loc = [100 * r["local_gain_rel"] for r in c["rows"]]
        ax.scatter([x - 0.1] * len(one), one, marker="o", color="#1f5fa8",
                   label="best single swap" if x == 0 else None)  # fmt: skip
        ax.scatter([x + 0.1] * len(loc), loc, marker="^", color="#c2571a",
                   label="swap local search (<= 5)" if x == 0 else None)  # fmt: skip
    ax.axhline(100 * eps_rel, color="0.4", ls="--", lw=1, label=f"H1 threshold {100 * eps_rel:g}%")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xticks(range(len(cells)), labels, fontsize=7)
    ax.set_ylabel("gain over greedy (% of F)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(cfg: dict[str, Any], _run_dir: Path | None) -> None:
    eps_rel = float(cfg.get("eps_rel", 0.005))
    cells = [cell(Path(rd)) for rd in cfg["run_dirs"]]
    allrows = []
    for c in cells:
        lines = [COLS, "|" + "---|" * 20] + [_row(r, c["tau"]) for r in c["rows"]]
        (Path(c["run_dir"]) / "swap_audit_summary.md").write_text("\n".join(lines) + "\n")
        allrows += [_row(r, c["tau"]) for r in c["rows"]]
    out = Path(cfg["out_dir"])
    agg = []
    for c in cells:
        rel = np.array([r["max_delta_rel"] for r in c["rows"]])  # (seeds,)
        agg.append({"run_dir": c["run_dir"], "tau": c["tau"], "n": c["rows"][0]["n"],
                    "steps": c["rows"][0]["steps"], "max_delta_rel": rel.tolist(),
                    "within_eps": int(np.sum(rel <= eps_rel)), "n_seeds": int(rel.size),
                    "one_swap_optimal": int(np.sum(rel <= 0)),
                    "local_gain_rel": [r["local_gain_rel"] for r in c["rows"]],
                    "audit_over_greedy": [r["audit_over_greedy"] for r in c["rows"]],
                    "agree": int(sum(r["selinv_agree"] for r in c["rows"])),
                    "greedy_over_opt_lb": [r.get("greedy_over_opt_lb") for r in c["rows"]],
                    "violations": int(sum(r["bound_violations"] for r in c["rows"]))})  # fmt: skip
    write_json(out / "swap_audit_summary.json", agg)
    plot(cells, eps_rel, out / "swap_audit_summary.pdf")
    head = ["| n | steps | tau | max Delta/F <= eps | 1-swap optimal | agree | viol |",
            "|---|---|---|---|---|---|---|"]  # fmt: skip
    head += [f"| {a['n']} | {a['steps']} | {a['tau']:g} | {a['within_eps']}/{a['n_seeds']} "
             f"| {a['one_swap_optimal']}/{a['n_seeds']} | {a['agree']}/{a['n_seeds']} "
             f"| {a['violations']} |" for a in agg]  # fmt: skip
    text = "\n".join(head) + "\n\n" + "\n".join([COLS, "|" + "---|" * 20] + allrows) + "\n"
    (out / "swap_audit_summary.md").write_text(text)
    print(text)
