"""Sparse referee (direct.steps + direct.fallback) must reproduce the per-step referee."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.experiments.acquire import run
from src.utils.config import load_config

SANITY = "configs/ideas/recycled-3d/sanity.yaml"
SMALL = ["problem.graph.side=6", "greedy_steps=4", "problem.pool.size=40"]


def _rows(cfg: dict, d: Path) -> list[dict]:
    cfg["output"]["shard"] = None
    d.mkdir(parents=True, exist_ok=True)
    run(cfg, d)
    return [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]


def test_sparse_referee_matches_full(tmp_path):
    full = _rows(load_config(SANITY, SMALL), tmp_path / "full")
    sparse_cfg = load_config(SANITY, [*SMALL, "direct.steps=[0,3]", "direct.fallback=woodbury_nd"])
    sparse = _rows(sparse_cfg, tmp_path / "sparse")
    key = lambda r: (r["step"], r["method"])  # noqa: E731
    f = {key(r): r for r in full}
    s = {key(r): r for r in sparse}
    direct = sparse_cfg["direct"]["name"]
    # Fresh referee rows only on the listed steps; every method row on every step.
    assert {k[0] for k in s if k[1] == direct} == {0, 3}
    for k, r in s.items():
        assert r["chosen"] == f[k]["chosen"] and r["is_best"] == f[k]["is_best"]
        assert r["ref_source"] == ("direct" if k[0] in (0, 3) else "woodbury_nd")
        if k[1] == direct:
            assert r["ref_check_max_rel"] < 1e-8  # rank-1 updated scores agree with fresh solve


def test_steps_without_fallback_rejected(tmp_path):
    cfg = load_config(SANITY, [*SMALL, "direct.steps=[0]"])
    with pytest.raises(ValueError, match="fallback"):
        _rows(cfg, tmp_path)
