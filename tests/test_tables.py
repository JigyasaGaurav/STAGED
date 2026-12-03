"""Report tables: cells come from compare json files; missing files show '--'."""

from __future__ import annotations

import json

from src.analysis.tables import ratio_cell, render_table


def test_ratio_cell_reads_overall_and_marks_missing(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"overall": {"geo_mean_ratio": 0.8791, "ci95": [0.861, 0.904]}}))
    assert ratio_cell(f, 3) == "$0.879$ {\\small $[0.86, 0.90]$}"
    assert ratio_cell(tmp_path / "missing.json", 3) == "--"


def test_render_table_has_one_row_per_comparison(tmp_path):
    (tmp_path / "c.json").write_text(
        json.dumps({"overall": {"geo_mean_ratio": 1.0, "ci95": [1, 1]}})
    )
    rows = [{"label": "r1", "compare": "c"}, {"label": "r2", "compare": "nope"}]
    spec = {"name": "t", "caption": "cap", "rows": rows,
            "columns": [{"header": "A", "run_dir": str(tmp_path)}]}  # fmt: skip
    tex = render_table(spec, 2)
    assert "r1 & $1.00$" in tex and "r2 & --" in tex and "\\label{tab:t}" in tex


def test_records_table_filters_sorts_and_formats(tmp_path):
    rows = [
        {"m": "a", "n": 20, "v": 0.5},
        {"m": "b", "n": 5, "v": 9.0},
        {"m": "a", "n": 10, "v": 1.25},
    ]
    (tmp_path / "t.json").write_text(json.dumps({"rows": rows}))
    spec = {"name": "r", "caption": "c", "kind": "records", "source": str(tmp_path / "t.json"),
            "key": "rows", "where": {"m": "a"}, "sort": ["n"],
            "columns": [{"header": "n", "field": "n", "fmt": "d"},
                        {"header": "v", "field": "v", "fmt": ".1f", "math": True}]}  # fmt: skip
    body = [ln for ln in render_table(spec, 3).splitlines() if ln.endswith("\\\\")][1:]
    assert body == ["10 & $1.2$ \\\\", "20 & $0.5$ \\\\"]


def test_records_labels_map_raw_values(tmp_path):
    rows = [{"m": "fixed_10", "v": 1.0}, {"m": "other_x", "v": 0.0}]
    (tmp_path / "t.json").write_text(json.dumps({"rows": rows}))
    spec = {"name": "r", "caption": "c", "kind": "records", "source": str(tmp_path / "t.json"),
            "key": "rows", "columns": [
                {"header": "m", "field": "m", "labels": {"fixed_10": "fixed, 10 it."}},
                {"header": "v", "field": "v", "fmt": ".1f"}]}  # fmt: skip
    body = [ln for ln in render_table(spec, 3).splitlines() if ln.endswith("\\\\")][1:]
    assert body == ["fixed, 10 it. & 1.0 \\\\", "other_x & 0.0 \\\\"]


def test_records_concatenate_several_sources(tmp_path):
    for i, n in enumerate([30, 10]):
        (tmp_path / f"t{i}.json").write_text(json.dumps({"rows": [{"n": n}]}))
    spec = {"name": "r", "caption": "c", "kind": "records", "key": "rows", "sort": ["n"],
            "source": [str(tmp_path / "t0.json"), str(tmp_path / "t1.json")],
            "columns": [{"header": "n", "field": "n", "fmt": "d"}]}  # fmt: skip
    body = [ln for ln in render_table(spec, 3).splitlines() if ln.endswith("\\\\")][1:]
    assert body == ["10 \\\\", "30 \\\\"]


def test_ratio_cell_picks_one_sweep_group(tmp_path):
    import pytest

    f = tmp_path / "c.json"
    groups = [
        {"gp.tau": 0.1, "geo_mean_ratio": 0.545, "ci95": [0.53, 0.56]},
        {"gp.tau": 1.0, "geo_mean_ratio": 1.833, "ci95": [1.77, 1.90]},
    ]
    f.write_text(
        json.dumps({"overall": {"geo_mean_ratio": 1.0, "ci95": [0.7, 1.4]}, "groups": groups})
    )
    assert ratio_cell(f, 3, ci=False, group={"gp.tau": 0.1}) == "$0.545$"
    assert ratio_cell(f, 3, ci=False) == "$1.000$"
    with pytest.raises(ValueError):
        ratio_cell(f, 3, group={"gp.tau": 0.5})
