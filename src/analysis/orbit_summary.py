"""Task `orbit_summary`: rates and paired work ratios for an orbit_ties run dir.

Per (family, method): instances, share certified, share cap/unresolved, share correct
(is_best), false unique claims (status certified by a non-orbit method on an instance that
is symmetric by construction with >= 2 maximizers: a strict winner that does not exist),
near-tie claims (the same on perturbed instances; not provably false), share of
instances where the mirror map was verified, and mean work. Paired geometric-mean work
ratio of `ratio_a` / `ratio_b` per family. Writes orbit_summary.{json,md} into the run dir.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.summarize import load_records
from src.utils.io import write_json


def _claims(r: dict[str, Any]) -> bool:
    """A non-orbit method asserted a strict unique winner."""
    return r["status"] == "certified" and "n_orbits" not in r


def summarize_orbits(records: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    g: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        g[(r["family"], r["method"])].append(r)
    rows = []
    for (fam, m), rs in sorted(g.items()):
        tie = [r for r in rs if r["max_set_size"] >= 2]
        rows.append(
            {
                "family": fam,
                "method": m,
                "n": len(rs),
                "n_tied": len(tie),
                "certified": float(np.mean([r["status"] == "certified" for r in rs])),
                "certified_on_ties": float(np.mean([r["status"] == "certified" for r in tie]))
                if tie
                else None,
                "unresolved": float(np.mean([r["status"].startswith("cap") for r in rs])),
                "correct": float(np.mean([r["is_best"] for r in rs])),
                # exact ties only where the instance is symmetric by construction; on
                # perturbed near-ties (< 1e-12 rel on a float64 solve) a strict winner may exist
                "false_unique": int(sum(_claims(r) for r in tie if r["perturb"] == "none")),
                "near_tie_claims": int(sum(_claims(r) for r in tie if r["perturb"] != "none")),
                "verified": float(np.mean([r.get("n_verified", 0) > 0 for r in rs]))
                if "n_orbits" in rs[0]
                else None,
                "work_mean": float(np.mean([r["work_equiv"] for r in rs])),
            }
        )
    by: dict[tuple, dict[str, float]] = defaultdict(dict)
    for r in records:
        by[(r["family"], r["seed"], r["instance"])][r["method"]] = r["work_equiv"]
    ratios: dict[str, list[float]] = defaultdict(list)
    for (fam, _, _), w in by.items():
        if a in w and b in w and w[b] > 0:
            ratios[fam].append(w[a] / w[b])
    paired = {
        f: {"geo_mean": float(np.exp(np.mean(np.log(v)))), "n": len(v)} for f, v in ratios.items()
    }
    return {"rows": rows, "paired_work_ratio": {"a": a, "b": b, "by_family": paired}}


def run(cfg: dict[str, Any], run_dir: Path | None) -> None:
    rd = Path(cfg["run_dir"])
    res = summarize_orbits(load_records(rd), cfg["ratio_a"], cfg["ratio_b"])
    write_json(rd / "orbit_summary.json", res)
    lines = [
        "| family | method | n | tied | certified | cert. on ties | unresolved | correct "
        "| false unique | near-tie claims | verified | work |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    for r in res["rows"]:
        lines.append(
            f"| {r['family']} | {r['method']} | {r['n']} | {r['n_tied']} | {fmt(r['certified'])} | "
            f"{fmt(r['certified_on_ties'])} | {fmt(r['unresolved'])} | {fmt(r['correct'])} | "
            f"{r['false_unique']} | {r['near_tie_claims']} | {fmt(r['verified'])} | "
            f"{r['work_mean']:.0f} |"
        )
    p = res["paired_work_ratio"]
    lines += [
        "",
        f"Paired work {p['a']} / {p['b']} (geo mean): "
        + ", ".join(f"{f} {v['geo_mean']:.3f} (n={v['n']})" for f, v in p["by_family"].items()),
    ]
    (rd / "orbit_summary.md").write_text("\n".join(lines) + "\n")
    print(f"orbit_summary -> {rd}", flush=True)
