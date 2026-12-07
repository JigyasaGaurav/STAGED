"""heldout_compare (045): paired per-split ratios and calibration counts on toy run dirs."""

import json

from src.analysis.heldout_compare import compare


def _write_run(d, mse_greedy, pred_base):
    d.mkdir()
    rows = [
        {"tau": 1.0, "seed": 1, "budget": 0, "design": "base", "rep": -1,
         "mse_test": 10.0, "mse_train": 10.0, "pred_mse": pred_base},
        {"tau": 1.0, "seed": 1, "budget": 2, "design": "greedy", "rep": -1,
         "mse_test": mse_greedy, "mse_train": mse_greedy, "pred_mse": pred_base - 2.0},
        {"tau": 1.0, "seed": 1, "budget": 2, "design": "random", "rep": 0,
         "mse_test": 8.0, "mse_train": 8.0, "pred_mse": pred_base - 1.0},
    ]  # fmt: skip
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "panel.json").write_text(json.dumps({"fits": {"1.0": {"nll_train": 1.0, "s": 1.0,
                                  "sigma2": 0.5, "tau": 1.0}}}))  # fmt: skip


def test_compare_known_answer(tmp_path):
    _write_run(tmp_path / "a", 6.0, 10.0)  # calibrated base, emp red 4 vs pred 2
    _write_run(tmp_path / "b", 4.0, 5.0)  # base emp/pred 2, emp red 6 vs pred 2
    cfg = {"cal_band": [0.8, 1.25], "red_factor": 2.0, "h_ratio": 0.9, "reference": "A",
           "runs": [{"label": "A", "run_dir": str(tmp_path / "a"), "tau": 1.0},
                    {"label": "B", "run_dir": str(tmp_path / "b"), "tau": 1.0}]}  # fmt: skip
    a, b = compare(cfg)["models"]
    assert a["cal_splits"] == 1 and a["red_splits"] == 1 and a["ratio_mean"] == 0.75
    assert b["cal_splits"] == 0 and b["red_splits"] == 0 and b["ratio_splits"] == 1
    assert b["greedy_vs_ref_mean"] == 4.0 / 6.0


def test_compare_season_calibration(tmp_path):
    # 139: base rows with DJF/JJA fields get per-season emp/pred counts; runs without them do not
    _write_run(tmp_path / "a", 6.0, 10.0)
    _write_run(tmp_path / "s", 6.0, 10.0)
    rows = [json.loads(x) for x in (tmp_path / "s" / "metrics.jsonl").read_text().splitlines()]
    rows[0].update(mse_test_djf=20.0, pred_mse_djf=10.0, mse_test_jja=4.0, pred_mse_jja=4.5)
    (tmp_path / "s" / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cfg = {"cal_band": [0.8, 1.25], "red_factor": 2.0, "h_ratio": 0.9, "reference": "A",
           "runs": [{"label": "A", "run_dir": str(tmp_path / "a"), "tau": 1.0},
                    {"label": "S", "run_dir": str(tmp_path / "s"), "tau": 1.0}]}  # fmt: skip
    a, s = compare(cfg)["models"]
    assert "cal_djf" not in a
    assert s["cal_djf"] == [2.0] and s["cal_djf_splits"] == 0
    assert abs(s["cal_jja"][0] - 4.0 / 4.5) < 1e-12 and s["cal_jja_splits"] == 1
