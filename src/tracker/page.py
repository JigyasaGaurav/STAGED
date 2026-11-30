"""Self-contained HTML template for the discovery-tree page.

The CSS and vanilla JS live in `assets/` and are inlined, so the page needs no network.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

_ASSETS = Path(__file__).parent / "assets"


def _json_for_script(obj: Any) -> str:
    """JSON that cannot close the surrounding <script> element."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def html_page(state: dict[str, Any]) -> str:
    """Render the full self-contained page for a tracker state dict."""
    title = html.escape(f"{state['project']} discovery tree")
    css = (_ASSETS / "page.css").read_text()
    js = (_ASSETS / "page.js").read_text()
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<header>
<h1><span id="pname"></span> discovery tree</h1>
<div class="meta"><span>generated <b id="gen"></b></span><span><b id="days"></b></span>
<span>loop step <b id="step"></b></span><span id="counts"></span></div>
</header>
<main>
<section class="card">
<div class="treebar"><h2>Idea tree</h2><div class="zoom">
<button id="zin" aria-label="Zoom in">+</button>
<button id="zout" aria-label="Zoom out">&minus;</button>
<button id="zreset">reset</button></div></div>
<div id="treewrap"><svg id="tree" role="img" aria-label="Idea tree"></svg></div>
<div class="legend" id="legend" style="margin-top:8px"></div>
</section>
<aside class="card" id="panel" aria-live="polite"><div id="pbody"></div></aside>
<div class="lower">
<section class="card"><h2>Loop timeline</h2><ol class="log" id="log"></ol></section>
<section class="card"><h2>Latest daily summary <span class="muted" id="dname"></span></h2>
<div id="daily"></div></section>
</div>
</main>
<script type="application/json" id="state">{_json_for_script(state)}</script>
<script>{js}</script>
</body>
</html>
"""
