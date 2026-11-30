"""A small, safe markdown-to-HTML renderer for the notes embedded in the tracker page.

Supports headings, nested bullet/numbered lists, pipe tables, fenced code, paragraphs,
inline code, bold, italics, [text](url) links and bare http(s) URLs. All text is HTML-escaped
before any markup is added, and only http(s), mailto and relative link targets are kept,
so the output can be inserted into the page as-is.
"""

from __future__ import annotations

import html
import re

_LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_URL_RE = re.compile(r"(?<![\"'=>])\bhttps?://[^\s<>\"')]+[^\s<>\"').,;:]")
_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")


def _safe_href(url: str) -> str | None:
    url = html.unescape(url).strip()
    low = url.lower()
    if low.startswith(("http://", "https://", "mailto:")):
        return html.escape(url, quote=True)
    if ":" in url.split("/")[0]:  # any other scheme (javascript:, data:, ...) is dropped
        return None
    return html.escape(url, quote=True)


def inline(text: str) -> str:
    """Render inline markup of one line of raw markdown text into safe HTML."""
    codes: list[str] = []

    def stash(m: re.Match[str]) -> str:
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = _CODE_RE.sub(stash, text)  # code spans are protected from the rules below
    out = html.escape(text, quote=True)

    links: list[str] = []

    def link(m: re.Match[str]) -> str:
        href = _safe_href(m.group(2))
        label = m.group(1)
        if href is None:
            return label
        links.append(f'<a href="{href}" target="_blank" rel="noopener">{label}</a>')
        return f"\x01{len(links) - 1}\x01"

    out = _LINK_RE.sub(link, out)
    out = _URL_RE.sub(
        lambda m: f'<a href="{m.group(0)}" target="_blank" rel="noopener">{m.group(0)}</a>', out
    )
    out = _BOLD_RE.sub(r"<strong>\1</strong>", out)
    out = _ITALIC_RE.sub(r"<em>\1</em>", out)
    out = re.sub("\x01(\\d+)\x01", lambda m: links[int(m.group(1))], out)
    return re.sub("\x00(\\d+)\x00", lambda m: codes[int(m.group(1))], out)


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _render_table(rows: list[str]) -> str:
    head = _split_row(rows[0])
    body = [_split_row(r) for r in rows[2:]]
    th = "".join(f"<th>{inline(c)}</th>" for c in head)
    trs = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def _render_list(items: list[tuple[int, bool, str]]) -> str:
    """items: (indent, ordered, text) in document order; nesting follows indentation."""
    out: list[str] = []
    stack: list[tuple[int, str]] = []  # (indent, tag)
    for indent, ordered, text in items:
        tag = "ol" if ordered else "ul"
        while stack and indent < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if not stack or indent > stack[-1][0]:
            out.append(f"<{tag}><li>")
            stack.append((indent, tag))
        else:
            out.append("</li><li>")
        out.append(inline(text))
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


def render(md: str) -> str:
    """Render a markdown document to an HTML fragment (escaped, no scripts)."""
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    i = 0

    def flush_para() -> None:
        if para:
            out.append("<p>" + inline(" ".join(s.strip() for s in para)) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1 : j])) + "</code></pre>")
            i = j + 1
            continue
        if not stripped:
            flush_para()
            i += 1
            continue
        m = _HEADING_RE.match(stripped)
        if m:
            flush_para()
            level = min(len(m.group(1)) + 2, 6)  # notes sit under the panel title, so demote
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            i += 1
            continue
        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
            flush_para()
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                j += 1
            out.append(_render_table(lines[i:j]))
            i = j
            continue
        if _LIST_RE.match(line):
            flush_para()
            items: list[tuple[int, bool, str]] = []
            while i < len(lines):
                lm = _LIST_RE.match(lines[i])
                if lm:
                    ordered = lm.group(2)[0].isdigit()
                    items.append((len(lm.group(1).expandtabs(4)), ordered, lm.group(3)))
                elif lines[i].strip() and lines[i][:1].isspace() and items:
                    ind, ordd, txt = items[-1]  # continuation line of the previous item
                    items[-1] = (ind, ordd, txt + " " + lines[i].strip())
                else:
                    break
                i += 1
            out.append(_render_list(items))
            continue
        para.append(line)
        i += 1
    flush_para()
    return "\n".join(out)
