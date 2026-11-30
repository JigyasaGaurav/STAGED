"""Config inheritance: child overrides base, lists replace, overrides win."""

from __future__ import annotations

from src.experiments.acquire import sweep_points
from src.utils.config import load_config


def test_base_inheritance_and_overrides():
    cfg = load_config("configs/ideas/certified-pcg/sweep_knn.yaml", ["seeds=[1]"])
    assert cfg["seeds"] == [1]
    assert cfg["problem"]["graph"]["kind"] == "knn"
    assert cfg["problem"]["gp"]["sigma2"] == 0.5  # inherited from _base.yaml
    assert cfg["output"]["exp_name"] == "sweep_knn"
    assert "base" not in cfg


def test_child_methods_replace_base_list():
    cfg = load_config("configs/ideas/certified-pcg/ablation_ordering.yaml")
    assert [m["type"] for m in cfg["methods"]] == ["direct"] * 3


def test_sweep_points_cartesian():
    cfg = load_config("configs/ideas/certified-pcg/sweep_grid.yaml")
    pts = sweep_points(cfg)
    assert len(pts) == 3 * 3 * 2
    assert {p["problem"]["graph"]["side"] for p in pts} == {16, 32, 64}
