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
