"""Self-contained HTML template for the discovery-tree page.

The CSS and vanilla JS live in `assets/` and are inlined, so the page needs no network.
Layout: a compact header over a full-height workspace. The tree pane and the side panel
share the workspace through a draggable splitter; the panel holds the idea details,
the loop timeline and the daily summary as tabs, so no card ever overlaps another.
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
    body = (_ASSETS / "body.html").read_text()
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
{body}<script type="application/json" id="state">{_json_for_script(state)}</script>
<script>{js}</script>
</body>
</html>
"""
