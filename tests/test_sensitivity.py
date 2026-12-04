"""Weight-sensitivity task: W recovery, perturbation algebra, zero-noise and summary checks."""

from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp

from src.analysis.sensitivity import summarize
from src.experiments.sensitivity import perturbation, run, weights_from_precision
from src.gp.model import build_problem, laplacian
from src.graphs.build import jitter_weights
from src.utils.config import load_config

CFG = "configs/ideas/weight-sensitivity/sanity.yaml"


def _prob(seed=0):
    cfg = load_config(CFG)
    return build_problem(cfg["problem"], np.random.default_rng(seed))


def test_weights_recovered_from_precision():
    prob = _prob()
    W = weights_from_precision(prob.A)
    D = prob.A - laplacian(W)  # what is left must be tau I + observation diagonal
    assert abs(D - sp.diags(D.diagonal())).max() < 1e-14
    assert np.allclose(D.diagonal().min(), prob.lam_floor)


def test_perturbation_matches_rebuilt_precision():
    prob = _prob()
    W = weights_from_precision(prob.A)
    dA = perturbation(prob.A, 0.05, np.random.default_rng(1))
    Wp = jitter_weights(W, 0.05, np.random.default_rng(1))
    expect = laplacian(Wp) + (prob.A - laplacian(W))
    assert abs((prob.A + dA) - expect).max() < 1e-12
    assert abs(perturbation(prob.A, 0.0, np.random.default_rng(1))).max() < 1e-14


def test_zero_jitter_never_flips(tmp_path):
    cfg = load_config(CFG, ["noise.jitter=[0.0]", "noise.draws=2", "seeds=[3407]"])
    cfg["output"]["shard"] = None
    run(cfg, tmp_path)
    rows = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    ss = [r for r in rows if r["kind"] == "same_state"]
    assert ss and not any(r["flip"] for r in ss)
    assert all(r["rel_regret_clean"] == 0.0 for r in ss)
    assert all(r["identical"] for r in rows if r["kind"] == "own_path")


def test_summary_flip_rate_and_tight_split():
    base = {"kind": "same_state", "jitter": 0.01, "rank_clean": 1, "clean_pick_rel_regret": 0.0}
    ss = [
        {**base, "flip": f, "rel_regret_clean": r, "rel_gap_clean": g}
        for f, r, g in [
            (True, 1e-4, 1e-5),
            (False, 0.0, 1e-5),
            (False, 0.0, 0.1),
            (False, 0.0, 0.2),
        ]
    ]
    own = [
        {"kind": "own_path", "jitter": 0.01, "n_same": 5, "identical": True},
        {"kind": "own_path", "jitter": 0.01, "n_same": 2, "identical": False},
    ]
    (row,) = summarize(ss + own, [], 1e-3)
    assert row["flip_rate"] == 0.25 and row["flip_rate_tight"] == 0.5 and row["flip_rate_wide"] == 0
    assert row["regret_mean"] == 2.5e-5 and row["regret_mean_flipped"] == 1e-4
    assert row["flips_to_runner_up"] == 1.0 and row["own_path_identical"] == 0.5
