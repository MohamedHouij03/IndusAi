"""IndusAI design system: shell, navigation, headers, tables, tags, states and evidence blocks.

Every visual element of the pages is produced here, so the pages only describe content. Styles live in
frontend/styles/*.css; values shown are always escaped before being inserted into HTML.
"""

from __future__ import annotations

import datetime as dt
import html
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from components.api_client import ApiError, get_client
from components.icons import icon, mask_url, svg_img

FRONTEND = Path(__file__).resolve().parents[1]
STYLES = ("tokens.css", "layout.css", "components.css")

CATEGORY_LABELS = {
    "technical_datasheet": "Technical datasheet",
    "equipment_manual": "Equipment manual",
    "maintenance_report": "Maintenance report",
    "inspection_report": "Inspection report",
    "operating_procedure": "Operating procedure",
    "safety_document": "Safety document",
    "other_technical_document": "Other technical document",
}

TONES = {
    "indexed": "ok", "processing": "info", "pending": "warn", "failed": "error",
    "approved": "ok", "draft": "warn", "rejected": "error",
    "answered": "ok", "partial": "warn", "insufficient_information": "info",
    "satisfied": "ok", "not_satisfied": "error", "not_directly_comparable": "neutral",
    "verified": "ok", "found_elsewhere": "info", "not_found": "error", "missing": "neutral", "metadata": "info",
    "ok": "ok", "degraded": "warn",
}


# ------------------------------------------------------------------------------------------ navigation
@dataclass(frozen=True)
class NavItem:
    key: str
    group: str
    title: str
    short: str
    file: str
    icon: str
    number: str


NAV: tuple[NavItem, ...] = (
    NavItem("assistant", "Workspace", "Assistant", "Assistant", "pages/assistant.py", "message-square-text", "01"),
    NavItem("library", "Workspace", "Documents", "Documents", "pages/library.py", "files", "02"),
    NavItem("extraction", "Workspace", "Extraction", "Extraction", "pages/extraction.py", "scan-text", "03"),
    NavItem("comparison", "Workspace", "Comparison", "Comparison", "pages/comparison.py", "columns-3", "04"),
    NavItem("evaluation", "System", "Evaluation", "Evaluation", "pages/diagnostics.py", "flask-conical", "05"),
)
NAV_BY_KEY = {item.key: item for item in NAV}


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value))


def render(content: str) -> None:
    """Render trusted IndusAI markup (all dynamic values must already be escaped with `esc`)."""
    st.html(content)


def _stylesheet() -> str:
    css = "\n".join((FRONTEND / "styles" / name).read_text(encoding="utf-8") for name in STYLES)
    icons = "\n".join(
        f'.st-key-nav-{item.key} a[data-testid="stPageLink-NavLink"]::before '
        f"{{ -webkit-mask-image: {mask_url(item.icon)}; mask-image: {mask_url(item.icon)}; }}"
        for item in NAV
    )
    return f"<style>{css}\n{icons}</style>"


def load_styles() -> None:
    st.html(_stylesheet())


@st.cache_data(show_spinner=False)
def logo_svg(size: int = 30) -> str:
    return svg_img((FRONTEND / "static" / "logo.svg").read_text(encoding="utf-8"), size, size, "IndusAI")


def brand() -> None:
    render(f'<div class="ia-brand">{logo_svg(30)}<div><div class="ia-brand-word">IndusAI</div>'
           f'<div class="ia-brand-sub">Technical document assistant</div></div></div>')


def navigation(pages: dict[str, st.Page], current: str) -> None:
    """Grouped page links. Streamlit marks no active link, so the current page is styled by its container key."""
    render(f'<style>.st-key-nav-{current} a[data-testid="stPageLink-NavLink"] {{ background: var(--ia-elevated); }}'
           f' .st-key-nav-{current} a[data-testid="stPageLink-NavLink"] p '
           f'{{ color: var(--ia-text); font-weight: 500; }} .st-key-nav-{current} a[data-testid="stPageLink-NavLink"]::before '
           f'{{ background-color: var(--ia-text); opacity: 1; }}</style>')
    group = None
    for item in NAV:
        if item.group != group:
            group = item.group
            render(f'<div class="ia-nav-group">{esc(group)}</div>')
        with st.container(key=f"nav-{item.key}"):
            st.page_link(pages[item.key], label=item.short)


# ------------------------------------------------------------------------------------------ system status
@st.cache_data(ttl=20, show_spinner=False)
def system_status() -> dict:
    """Real backend state for the sidebar: reachability, health checks and version (never assumed)."""
    client = get_client()
    status = {"alive": client.alive(), "health": None, "version": None, "pipeline": None}
    if not status["alive"]:
        return status
    try:
        status["health"] = client.health(check_llm=True)
        status["version"] = status["health"].get("version")
        status["pipeline"] = client.pipeline()
    except ApiError:
        pass
    return status


def system_panel() -> None:
    status = system_status()
    rows: list[tuple[str, str, str]] = []
    if not status["alive"]:
        rows.append(("Backend", "unreachable", "error"))
    else:
        health = status["health"] or {}
        rows.append(("Backend", "connected" if health.get("status") == "ok" else health.get("status", "auth error"),
                     "ok" if health.get("status") == "ok" else "warn"))
        checks = health.get("checks", {})
        llm = checks.get("llm")
        if llm:
            name = llm["detail"].split(" ")[0] if llm["ok"] else "unavailable"
            rows.append(("LLM", name, "ok" if llm["ok"] else "warn"))
        pipeline = status["pipeline"]
        if pipeline:
            rows.append(("Embedding", pipeline["embedding_model"].split("/")[-1], ""))
            rows.append(("Vectors", f"{pipeline['indexed_vectors']} x {pipeline['embedding_dimension']}d", ""))
    if status["version"]:
        rows.append(("Version", f"v{status['version']}", ""))
    body = "".join(
        f'<div class="ia-sys-row"><span class="ia-sys-k">{esc(k)}</span><span class="ia-sys-v" title="{esc(v)}">'
        + (f'<span class="ia-dot {tone}"></span>' if tone else "") + f"{esc(v)}</span></div>"
        for k, v, tone in rows
    )
    render(f'<div class="ia-sys"><div class="ia-sys-title">Status</div>{body}</div>')


# ------------------------------------------------------------------------------------------ page structure
def page_header(key: str, title: str | None = None, description: str | None = None, context: str | None = None) -> None:
    item = NAV_BY_KEY[key]
    crumbs = f'{esc(item.group)}<span class="sep">/</span><b>{esc(item.short)}</b>'
    if context:
        crumbs += f'<span class="sep">/</span>{esc(context)}'
    desc = f'<div class="ia-desc">{esc(description)}</div>' if description else ""
    render(f'<div class="ia-header"><div class="ia-crumbs">{crumbs}</div>'
           f'<div class="ia-title">{esc(title or item.title)}</div>{desc}</div>')


def section(title: str, number: str | None = None, aside: str | None = None) -> None:
    no = f'<span class="ia-section-no">{esc(number)}</span>' if number else ""
    side = f'<span class="ia-section-aside">{esc(aside)}</span>' if aside else ""
    render(f'<div class="ia-section">{no}<span class="ia-section-title">{esc(title)}</span>'
           f'<span class="ia-section-rule"></span>{side}</div>')


def panel_label(text: str) -> None:
    render(f'<div class="ia-panel-label">{esc(text)}</div>')


def tag(text: str, tone: str = "neutral") -> str:
    return f'<span class="ia-tag {tone}">{esc(text)}</span>'


def status_tag(status: str | None) -> str:
    status = status or "unknown"
    return tag(status.replace("_", " "), TONES.get(status, "neutral"))


def dot(tone: str) -> str:
    return f'<span class="ia-dot {tone}"></span>'


def kv(pairs: Iterable[tuple[str, object]], text_keys: Iterable[str] = ()) -> str:
    text_keys = set(text_keys)
    rows = "".join(f'<dt>{esc(k)}</dt><dd class="{"text" if k in text_keys else ""}">{esc("-" if v in (None, "") else v)}</dd>'
                   for k, v in pairs)
    return f'<dl class="ia-kv">{rows}</dl>'


def table(headers: list[tuple[str, str]], rows: list[list[str]], extra_class: str = "", max_height: int | None = None) -> str:
    """headers: (label, css class of the column); rows: cells already escaped / formatted."""
    head = "".join(f"<th>{esc(label)}</th>" for label, _ in headers)
    body = "".join("<tr>" + "".join(f'<td class="{headers[i][1]}">{cell}</td>' for i, cell in enumerate(row)) + "</tr>"
                   for row in rows)
    style = f' style="max-height:{max_height}px;overflow-y:auto"' if max_height else ""
    return (f'<div class="ia-table-wrap"{style}><table class="ia-table {extra_class}"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def empty(title: str, text: str = "", icon_name: str = "inbox") -> None:
    render(f'<div class="ia-empty">{icon(icon_name, 20)}<div><div class="ia-empty-title">{esc(title)}</div>'
           f"<div>{esc(text)}</div></div></div>")


def alert(text: str, tone: str = "info") -> None:
    name = {"error": "circle-alert", "warn": "triangle-alert", "ok": "circle-check"}.get(tone, "info")
    color = {"error": "#B0413E", "warn": "#9A6B1F", "ok": "#3E7B58"}.get(tone, "#44698F")
    render(f'<div class="ia-alert {tone}">{icon(name, 15, color)}<div>{esc(text)}</div></div>')


def show_api_error(error: ApiError) -> None:
    alert(error.message, "error")


def flash(message: str, kind: str = "ok") -> None:
    st.session_state["_flash"] = (message, kind)


def render_flash() -> None:
    if item := st.session_state.pop("_flash", None):
        message, kind = item
        alert(message, {"success": "ok", "warning": "warn", "error": "error"}.get(kind, kind))


# ------------------------------------------------------------------------------------------ formatting
def category_label(category: str | None) -> str:
    return CATEGORY_LABELS.get(category or "", category or "-")


def doc_code(document_id: int | str) -> str:
    return f"DOC-{int(document_id):03d}"


def fmt_time(value: str | None, with_date: bool = True) -> str:
    if not value:
        return "-"
    try:
        moment = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return moment.strftime("%Y-%m-%d %H:%M" if with_date else "%H:%M:%S")


def fmt_score(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def score_bar(value: float | None, low: float = 0.75, high: float = 0.95) -> str:
    """Cosine similarity with a small scale bar (E5 similarities live in a narrow band)."""
    if value is None:
        return '<span class="ia-muted">-</span>'
    width = max(0.0, min(1.0, (value - low) / (high - low))) * 100
    return f'<span class="ia-score"><span class="ia-score-bar"><i style="width:{width:.0f}%"></i></span>{value:.3f}</span>'


def document_label(document: dict) -> str:
    return f"{doc_code(document['id'])}  {document['original_filename']}  -  {document['title'][:70]}"


def evaluation_engine(result: dict) -> str:
    """Generator that actually produced the answers of an evaluation run (read from the per-question records).

    A run made while the LLM server was down falls back to extractive quotes; it must not be presented as an LLM run.
    """
    rows = result.get("per_question", []) + result.get("tests", [])
    fallbacks = sum(1 for row in rows if row.get("generation") == "extractive_fallback"
                    or (row.get("generation") is None and row.get("engine") == "extractive"))
    if fallbacks:
        return f"extractive fallback for {fallbacks} answer(s) (LLM unreachable during the run)"
    return result.get("llm") or "-"
