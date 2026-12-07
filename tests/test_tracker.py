"""Discovery-tree page: tolerant node parsing, tree layout, and a self-contained HTML page."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from src.tracker.build import build_state, layout, parse_node, parse_queue, redact, run
from src.tracker.markdown import render

ROOT = """id: 001-root
parent: null
title: Root idea
decision: go
decided_on: 2026-11-29
"""
CHILD = """id: 002-child   # first child
parent: 001-root
title: Child with metrics
metrics:
  work_ratio: {mean: 0.9, ci95: [0.8, 1.0], n_instances: 12, extra_key: yes}
  plain: 3
experiments:
  - results_dir: results/x/20261130/a/
    seeds: [3407, 3408]
decision: parked  # verdict: modest gain
doc: 002_note.md
"""
SPARSE = "id: 003-bare\nparent: 002-child\n"  # almost every field missing
BROKEN = "parent: 001-root\ntitle: [unclosed\ndecision: NO_GO\n"  # invalid YAML, no id


def _write_inputs(tmp_path: Path) -> dict:
    docs = tmp_path / "docs"
    nodes = docs / "tree" / "nodes"
    nodes.mkdir(parents=True)
    for name, text in [("001-root", ROOT), ("002-child", CHILD), ("003-bare", SPARSE),
                       ("005-broken", BROKEN)]:  # fmt: skip
        (nodes / f"{name}.yaml").write_text(text)
    (docs / "notes").mkdir()
    (docs / "notes" / "002_note.md").write_text(
        "# Note\n\n- point `code` with [link](https://example.org)\n  - nested\n\n"
        "| a | b |\n|---|---|\n| 1 | <script>x</script> |\n"
    )
    (docs / "agents").mkdir()
    (docs / "daily").mkdir()
    (docs / "daily" / "20261130.md").write_text("# Day\n\n- did a thing\n")
    (docs / "ideas_queue.md").write_text(
        "## Registry\n| id | idea | owner | branch | status | updated |\n"
        "|---|---|---|---|---|---|\n"
        "| 001 | root | user | main | go | 2026-11-29 |\n"
        "| 004 | queued one | loop | feat/q | running | 2026-11-30 |\n\n"
        "## Unnumbered candidates (ranked)\n1. Gap sweep benchmark: near ties.\n   More text.\n"
        "2. [partly covered] Flop accounting (scale): LU vs PCG.\n"
    )
    (docs / "loop_log.md").write_text(
        "- 2026-11-30T04:00:00-06:00 | main | first\n- 2026-11-30T09:00:00-06:00 | loop | second\n"
    )
    (docs / "checkpoint.json").write_text(json.dumps({"step": "done", "idea_id": "002-child"}))
    site = tmp_path / "site"
    return {
        "task": "tracker", "project_name": "Test", "deadline": "2026-12-16", "today": "2026-11-30",
        "nodes_dir": str(nodes), "queue_file": str(docs / "ideas_queue.md"),
        "log_file": str(docs / "loop_log.md"), "daily_dir": str(docs / "daily"),
        "checkpoint_file": str(docs / "checkpoint.json"), "agents_dir": str(docs / "agents"),
        "notes_dir": str(docs / "notes"), "out_html": str(site / "index.html"),
        "out_json": str(site / "state.json"), "show_queue": True, "ghost_parent": None,
        "log_limit": 40, "redact": {}, "redact_file": None,
    }  # fmt: skip


def test_parse_tolerates_comments_missing_fields_and_bad_yaml(tmp_path):
    cfg = _write_inputs(tmp_path)
    nodes = Path(cfg["nodes_dir"])
    child = parse_node(nodes / "002-child.yaml")
    assert child["id"] == "002-child" and child["decision"] == "parked"
    assert child["comments"]["decision"] == "verdict: modest gain"
    assert child["metrics"]["work_ratio"]["n_instances"] == 12
    assert child["metrics"]["plain"] == {"value": 3}
    bare = parse_node(nodes / "003-bare.yaml")
    assert bare["decision"] == "proposed" and bare["title"] == "003-bare"
    assert bare["experiments"] == [] and bare["metrics"] == {}
    broken = parse_node(nodes / "005-broken.yaml")
    assert broken["id"] == "005-broken" and broken["decision"] == "no-go"
    assert broken["parent"] == "001-root" and broken["problems"]
    root = parse_node(nodes / "001-root.yaml")
    assert root["parent"] is None and root["decided_on"] == "2026-11-29"


def test_layout_one_position_per_node_parents_above_children():
    nodes = [{"id": "a", "parent": None}, {"id": "b", "parent": "a"}, {"id": "c", "parent": "a"},
             {"id": "d", "parent": "b"}, {"id": "e", "parent": "missing"},
             {"id": "f", "parent": "g"}, {"id": "g", "parent": "f"}]  # fmt: skip
    pos = layout(nodes)
    assert set(pos) == {n["id"] for n in nodes}
    for n in nodes:
        if n["parent"] in pos and pos[n["id"]][1] > 0:
            assert pos[n["parent"]][1] == pos[n["id"]][1] - 1
    assert pos["a"][1] == 0 and pos["e"][1] == 0
    assert pos["b"][0] <= pos["a"][0] <= pos["c"][0]
    assert len({p for p in pos.values()}) == len(pos)  # no two nodes overlap


def test_queue_parsing(tmp_path):
    cfg = _write_inputs(tmp_path)
    q = parse_queue(Path(cfg["queue_file"]))
    assert [r["id"] for r in q["registry"]] == ["001", "004"]
    assert [c["title"] for c in q["candidates"]] == ["Gap sweep benchmark", "Flop accounting"]


def test_page_is_self_contained_and_lists_every_node(tmp_path):
    cfg = _write_inputs(tmp_path)
    run(cfg)
    page = Path(cfg["out_html"]).read_text()
    state = json.loads(Path(cfg["out_json"]).read_text())
    ids = [n["id"] for n in state["nodes"]]
    assert {"001-root", "002-child", "003-bare", "005-broken", "004-queued", "q1"} <= set(ids)
    for nid in ids:
        assert nid in page
    tags = re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", page, re.I)
    assert tags and not any(re.search(r"(src|href)\s*=", t, re.I) for t in tags)
    assert "</script>" not in page.split('id="state">')[1].split("</script>")[0]
    assert "<script>x" not in page  # note content is escaped, also inside the JSON blob
    assert state["days_left"] == 16 and state["log"][0]["text"] == "second"
    edges = {(e["from"], e["to"]) for e in state["edges"]}
    assert ("001-root", "002-child") in edges and ("002-child", "q1") in edges

    class P(HTMLParser):
        ids: set[str] = set()

        def handle_starttag(self, tag, attrs):
            self.ids.update(v for k, v in attrs if k == "id" and v)

    p = P()
    p.feed(page)
    # One workspace: tree pane, splitter and a tabbed side panel (timeline and daily live
    # in tabs, so no card can overlap the details panel).
    assert {"work", "treepane", "tree", "mini", "search", "splitter", "panel"} <= p.ids
    assert {"pane-idea", "pane-log", "pane-daily", "pbody", "log", "daily"} <= p.ids
    assert "{body}" not in page


def test_markdown_escapes_and_drops_unsafe_links():
    out = render("hi <b>x</b> [a](javascript:alert(1)) **bold** https://ex.org/p.")
    assert "<b>" not in out and "&lt;b&gt;" in out and "javascript" not in out
    assert "<strong>bold</strong>" in out and 'href="https://ex.org/p"' in out


def test_redact_replaces_whole_words(tmp_path):
    out = redact({"k": ["Foo said hi", "the foo session"]}, {"foo": ""})
    assert out == {"k": ["said hi", "the session"]}
    cfg = _write_inputs(tmp_path)
    cfg["redact"] = {"Child": "Kid"}
    assert any(n["title"] == "Kid with metrics" for n in build_state(cfg)["nodes"])
