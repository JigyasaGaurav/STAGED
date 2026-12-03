"""Task `tracker`: build the private discovery-tree page from the idea-tree node files.

Reads the node YAMLs, the ideas queue, the loop log, the latest daily summary and the loop
checkpoint, collects them into one state dict, and writes a self-contained `index.html`
(data, CSS and JS inline, no network access) plus `state.json` beside it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

from src.tracker.markdown import render
from src.tracker.page import html_page
from src.utils.io import write_json

DECISIONS = ("proposed", "running", "go", "no-go", "parked")
FIELDS: dict[str, Any] = {
    "id": None,
    "parent": None,
    "title": "",
    "created": None,
    "branch": None,
    "commit": None,
    "doc": None,
    "origin": None,
    "operator": None,
    "hypothesis": None,
    "method": None,
    "experiments": [],
    "metrics": {},
    "finding": None,
    "decision": "proposed",
    "rationale": None,
    "decided_on": None,
}
_TOP_KEY_RE = re.compile(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$")
_LOG_RE = re.compile(r"^\s*[-*]\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.*)$")
_ROW_ID_RE = re.compile(r"^\d{3}$")


# ---------------------------------------------------------------- parsing helpers


def _plain(x: Any) -> Any:
    """Make YAML values JSON-safe (dates -> ISO strings), recursively."""
    if isinstance(x, dt.date | dt.datetime):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x


def _strip_comment(value: str) -> tuple[str, str | None]:
    """Split `value  # comment` outside quotes; returns (value, comment or None)."""
    quote = None
    for k, ch in enumerate(value):
        if ch in "\"'" and quote is None:
            quote = ch
        elif ch == quote:
            quote = None
        elif ch == "#" and quote is None and (k == 0 or value[k - 1].isspace()):
            return value[:k].rstrip(), value[k + 1 :].strip() or None
    return value, None


def _inline_comments(text: str) -> dict[str, str]:
    """Comments written after top-level `key: value` lines (YAML drops them; we keep them)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = _TOP_KEY_RE.match(line)
        if m:
            _, comment = _strip_comment(m.group(2))
            if comment:
                out[m.group(1)] = comment
    return out


def _fallback_parse(text: str) -> dict[str, Any]:
    """Best-effort `key: value` reader for node files that are not valid YAML."""
    out: dict[str, Any] = {}
    for line in text.splitlines():
        m = _TOP_KEY_RE.match(line)
        if not m:
            continue
        value, _ = _strip_comment(m.group(2))
        try:
            out[m.group(1)] = yaml.safe_load(value) if value else None
        except yaml.YAMLError:
            out[m.group(1)] = value.strip()
    return out


def _metrics(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): (v if isinstance(v, dict) else {"value": v}) for k, v in raw.items()}


def _experiments(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [e if isinstance(e, dict) else {"results_dir": str(e)} for e in raw]


def parse_node(path: Path) -> dict[str, Any]:
    """Read one node YAML, tolerating missing fields, inline comments and invalid YAML."""
    text = path.read_text()
    problems: list[str] = []
    try:
        raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise yaml.YAMLError("top level is not a mapping")
    except yaml.YAMLError as err:
        problems.append(f"invalid YAML, read line by line ({str(err).splitlines()[0]})")
        raw = _fallback_parse(text)
    raw = _plain(raw)
    node = {k: raw.get(k, v) for k, v in FIELDS.items()}
    node["extra"] = {k: v for k, v in raw.items() if k not in FIELDS}
    node["comments"] = _inline_comments(text)
    if not node["id"]:
        node["id"] = path.stem
        problems.append("missing id; used the file name")
    node["id"] = str(node["id"])
    node["parent"] = str(node["parent"]) if node["parent"] not in (None, "", "null") else None
    node["title"] = str(node["title"] or node["id"])
    decision = str(node["decision"] or "proposed").strip().lower().replace("_", "-")
    if decision == "nogo":
        decision = "no-go"
    if decision not in DECISIONS:
        problems.append(f"unknown decision {node['decision']!r}; shown as proposed")
        decision = "proposed"
    node["decision"] = decision
    node["metrics"] = _metrics(node["metrics"])
    node["experiments"] = _experiments(node["experiments"])
    for k in ("commit", "created", "decided_on"):
        if node[k] is not None:
            node[k] = str(node[k])
    node["problems"] = problems
    node["ghost"] = False
    return node


def headline_metric(metrics: dict[str, dict[str, Any]]) -> str | None:
    """Short badge text from the first metric that has a numeric mean or value."""
    for name, m in metrics.items():
        v = m.get("mean", m.get("value"))
        if isinstance(v, int | float) and not isinstance(v, bool):
            return f"{name}: {v:,.0f}" if abs(v) >= 1000 else f"{name}: {v:.3g}"
    return None


def load_nodes(nodes_dir: Path) -> list[dict[str, Any]]:
    nodes = [
        parse_node(p) for p in sorted(nodes_dir.glob("*.yaml")) + sorted(nodes_dir.glob("*.yml"))
    ]
    seen: set[str] = set()
    for n in nodes:
        if n["id"] in seen:
            n["problems"].append("duplicate id")
        seen.add(n["id"])
        n["headline"] = headline_metric(n["metrics"])
    return nodes


def parse_queue(path: Path) -> dict[str, Any]:
    """Registry table rows and the numbered list of unnumbered candidates."""
    if not path.is_file():
        return {"registry": [], "candidates": [], "next_free": None}
    text = path.read_text()
    registry: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None and "id" in [c.lower() for c in cells]:
            header = [c.lower() for c in cells]
        elif header and cells and _ROW_ID_RE.match(cells[0]):
            registry.append(dict(zip(header, cells, strict=False)))
    m = re.search(r"Next free number:\s*(\d+)", text)
    candidates: list[dict[str, Any]] = []
    sec = re.search(r"^##\s+Unnumbered candidates.*?$(.*?)(?=^##\s|\Z)", text, re.M | re.S)
    if sec:
        for item in re.split(r"^\s*(?=\d+\.\s)", sec.group(1), flags=re.M):
            im = re.match(r"(\d+)\.\s+(.*)", item.strip(), re.S)
            if not im:
                continue
            body = " ".join(s.strip() for s in im.group(2).splitlines())
            short = re.sub(r"^\[[^\]]*\]\s*", "", body)  # drop a leading [status] remark
            short = re.split(r"[:(]|\.\s", short, maxsplit=1)[0].strip().rstrip(".")
            candidates.append({"rank": int(im.group(1)), "title": short, "text": body})
    return {"registry": registry, "candidates": candidates, "next_free": m and m.group(1)}


def parse_log(path: Path, limit: int) -> list[dict[str, str]]:
    """`- <ISO time> | <who> | <text>` lines, newest first."""
    if not path.is_file():
        return []
    events = []
    for line in path.read_text().splitlines():
        m = _LOG_RE.match(line)
        if m:
            events.append({"time": m.group(1), "who": m.group(2), "text": m.group(3).strip()})
    events.sort(key=lambda e: e["time"], reverse=True)
    return events[:limit]


def latest_daily(daily_dir: Path) -> dict[str, str] | None:
    files = sorted(daily_dir.glob("*.md")) if daily_dir.is_dir() else []
    if not files:
        return None
    return {"name": files[-1].stem, "html": render(files[-1].read_text())}


def read_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        cp = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"step": "unreadable checkpoint"}
    return cp if isinstance(cp, dict) else {}


# ---------------------------------------------------------------- tree


def add_ghosts(
    nodes: list[dict[str, Any]], queue: dict[str, Any], ghost_parent: str | None
) -> list[dict[str, Any]]:
    """Queued ideas without a node file become dashed ghost nodes under `ghost_parent`."""
    ids = {n["id"] for n in nodes}
    nums = {n["id"][:3] for n in nodes}
    parent = ghost_parent if ghost_parent in ids else (nodes[-1]["id"] if nodes else None)
    ghosts: list[dict[str, Any]] = []
    for row in queue["registry"]:
        if row.get("id") in nums:
            continue
        ghosts.append({**FIELDS, "id": f"{row['id']}-queued", "parent": parent,
                       "title": row.get("idea", ""), "branch": row.get("branch"),
                       "method": None, "finding": row.get("status"),
                       "extra": {k: v for k, v in row.items() if k != "id"}})  # fmt: skip
    for c in queue["candidates"]:
        ghosts.append({**FIELDS, "id": f"q{c['rank']}", "parent": parent, "title": c["title"],
                       "method": c["text"], "extra": {"queue rank": c["rank"]}})  # fmt: skip
    for g in ghosts:
        g.update(ghost=True, decision="queued", headline=None, comments={}, problems=[],
                 experiments=[], metrics={})  # fmt: skip
    return ghosts


def layout(nodes: list[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    """Tidy top-down layout: leaves take consecutive slots, parents sit over their children.

    Returns {id: (x slot, depth)}. Nodes whose parent is unknown (or in a cycle) become roots.
    """
    ids = [n["id"] for n in nodes]
    known = set(ids)
    parent = {n["id"]: n["parent"] if n["parent"] in known else None for n in nodes}
    for nid in ids:  # break cycles: walk up; if we come back to nid, cut its parent link
        seen, cur = {nid}, parent[nid]
        while cur is not None and cur not in seen:
            seen.add(cur)
            cur = parent[cur]
        if cur is not None:
            parent[nid] = None
    children: dict[str | None, list[str]] = {nid: [] for nid in ids}
    children[None] = []
    for nid in ids:
        children[parent[nid]].append(nid)
    pos: dict[str, tuple[float, int]] = {}
    next_slot = 0.0

    def place(nid: str, depth: int) -> float:
        nonlocal next_slot
        kids = children[nid]
        if not kids:
            x = next_slot
            next_slot += 1.0
        else:
            xs = [place(k, depth + 1) for k in kids]
            x = (xs[0] + xs[-1]) / 2.0
        pos[nid] = (x, depth)
        return x

    for root in children[None]:
        place(root, 0)
    return pos


# ---------------------------------------------------------------- redaction and assembly


def _load_redact(cfg: dict[str, Any]) -> dict[str, str]:
    terms = dict(cfg.get("redact") or {})
    rf = cfg.get("redact_file")
    if rf and Path(rf).is_file():
        loaded = yaml.safe_load(Path(rf).read_text()) or {}
        if isinstance(loaded, dict):
            terms = {**{str(k): str(v or "") for k, v in loaded.items()}, **terms}
    return {k: v or "" for k, v in terms.items()}


def redact(obj: Any, terms: dict[str, str]) -> Any:
    """Replace terms (case-insensitive, not inside a longer alphanumeric word) in every string
    of a nested structure. Longer terms go first, so a phrase wins over a word inside it."""
    if not terms:
        return obj
    if isinstance(obj, str):
        for term in sorted(terms, key=len, reverse=True):
            rep = terms[term]
            tail = "" if rep else r"[ \t]?"  # dropping a word also drops one following space
            pat = rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9]){tail}"
            obj = re.sub(pat, rep, obj, flags=re.I)
        return obj
    if isinstance(obj, dict):
        return {redact(k, terms): redact(v, terms) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, terms) for v in obj]
    return obj


def build_state(cfg: dict[str, Any]) -> dict[str, Any]:
    """Collect every input into one JSON-safe state dict."""
    today = dt.date.fromisoformat(str(cfg["today"])) if cfg.get("today") else dt.date.today()
    deadline = dt.date.fromisoformat(str(cfg["deadline"]))
    notes_dir, agents_dir = Path(cfg["notes_dir"]), Path(cfg["agents_dir"])
    nodes = load_nodes(Path(cfg["nodes_dir"]))
    for n in nodes:
        doc = n["doc"]
        note = notes_dir / doc if doc else None
        n["note_html"] = render(note.read_text()) if note and note.is_file() else None
        n["note_path"] = str(note) if note and note.is_file() else None
        n["agent_doc_path"] = (
            str(agents_dir / doc) if doc and (agents_dir / doc).is_file() else None
        )
        if doc and not n["note_path"]:
            n["problems"].append(f"note {doc} not found")
    queue = parse_queue(Path(cfg["queue_file"]))
    cp = read_checkpoint(Path(cfg["checkpoint_file"]))
    ghost_parent = cfg.get("ghost_parent") or cp.get("idea_id")
    all_nodes = nodes + (
        add_ghosts(nodes, queue, ghost_parent) if cfg.get("show_queue", True) else []
    )
    pos = layout(all_nodes)
    for n in all_nodes:
        n["x"], n["depth"] = pos[n["id"]]
    edges = [{"from": n["parent"], "to": n["id"]} for n in all_nodes if n["parent"] in pos]
    state = {
        "project": cfg.get("project_name", "Project"),
        "generated": dt.datetime.now().isoformat(timespec="minutes"),
        "today": today.isoformat(),
        "deadline": deadline.isoformat(),
        "days_left": (deadline - today).days,
        "checkpoint": {
            k: cp.get(k)
            for k in ("step", "idea_id", "cycle_id", "next_action", "verdict", "last_updated")
        },  # fmt: skip
        "nodes": all_nodes,
        "edges": edges,
        "queue": queue,
        "log": parse_log(Path(cfg["log_file"]), int(cfg.get("log_limit", 40))),
        "daily": latest_daily(Path(cfg["daily_dir"])),
    }
    return redact(state, _load_redact(cfg))


def run(cfg: dict[str, Any], run_dir: Path | None = None) -> None:
    """Write index.html and state.json to the configured output paths."""
    state = build_state(cfg)
    out_html, out_json = Path(cfg["out_html"]), Path(cfg["out_json"])
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_page(state))
    write_json(out_json, state)
    problems = [(n["id"], p) for n in state["nodes"] for p in n.get("problems", [])]
    for nid, p in problems:
        print(f"warning: {nid}: {p}")
    print(f"tracker: {len(state['nodes'])} nodes -> {out_html}")
    enc = cfg.get("encrypted") or {}
    if enc.get("out_html"):
        # Password from an environment variable or a private file, never from the config itself.
        pw = os.environ.get(enc.get("password_env", "TRACKER_PASSWORD"), "")
        pw_file = enc.get("password_file")
        if not pw and pw_file and Path(pw_file).exists():
            pw = Path(pw_file).read_text().strip()
        if not pw:
            print("encrypted copy skipped: no password (set the env var or password_file)")
        else:
            from src.tracker.encrypt import write_encrypted

            write_encrypted(
                out_html, Path(enc["out_html"]), pw, int(enc.get("iterations", 600_000))
            )
            print(f"tracker: encrypted copy -> {enc['out_html']}")
