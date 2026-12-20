"""Comparison page: specification matrix across documents and requirement checks (computed in Python, not by the LLM)."""

from __future__ import annotations

import streamlit as st

from components.api_client import ApiError, get_client
from components.ui import empty, esc, page_header, render, show_api_error, tag

api = get_client()
page_header("comparison", description="Compare documented values and check them against requirements.")

REQUIREMENT_STATES = {
    "satisfied": ("meets", "ok"),
    "not_satisfied": ("does not meet", "error"),
    "insufficient_information": ("not documented", "neutral"),
    "not_directly_comparable": ("not comparable", "warn"),
}

try:
    documents = [d for d in api.documents() if d["status"] == "indexed"]
except ApiError as error:
    show_api_error(error)
    st.stop()
if len(documents) < 2:
    empty("At least two indexed documents are needed", "", "columns-3")
    st.stop()

by_id = {d["id"]: d for d in documents}
label = lambda i: by_id[i]["original_filename"]  # noqa: E731


def matrix(head: str, body: list[str]) -> None:
    render(f'<div class="ia-table-wrap" style="max-height:640px;overflow-y:auto"><table class="ia-table ia-matrix">'
           f'<thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>')


def value_html(v: dict, display: str) -> str:
    variant = f'<span class="variant">{esc(v["variant"])}</span>' if v.get("variant") else ""
    ref = f' <span class="ref">p.{v["page"]}</span>' if v.get("page") else ""
    cond = f'<span class="cond">{esc(v["conditions"])}</span>' if v.get("conditions") else ""
    return f'<div class="v">{esc(display)}{variant}{ref}{cond}</div>'


tab_matrix, tab_requirements = st.tabs(["Specifications", "Requirements"])

with tab_matrix:
    c_docs, c_common, c_run = st.columns([4, 1.3, 1], vertical_alignment="bottom")
    chosen = c_docs.multiselect("Documents", list(by_id), default=list(by_id)[:3], format_func=label,
                                max_selections=6, key="cmp_docs")
    common_only = c_common.toggle("Common parameters only", value=True, key="cmp_common")
    if c_run.button("Compare", type="primary", width="stretch", disabled=len(chosen) < 2):
        try:
            with st.spinner("Comparing..."):
                st.session_state["comparison"] = api.compare(chosen, common_only)
        except ApiError as error:
            show_api_error(error)
    result = st.session_state.get("comparison")
    if result:
        docs = result["documents"]
        head = ("<tr><th>Parameter</th>" + "".join(f'<th>{esc(d["filename"])}</th>' for d in docs)
                + "<th></th></tr>")
        body = []
        for row in sorted(result["rows"], key=lambda r: r["parameter"]):
            cells = []
            for d in docs:
                # an absent parameter is a placeholder cell {"display": "Not documented"} without page
                values = [v for v in row["values"].get(str(d["id"])) or []
                          if not (v.get("display") == "Not documented" and not v.get("page"))]
                cells.append('<td class="val">' + ("".join(value_html(v, v["display"]) for v in values)
                                                   or '<span class="na">not documented</span>') + "</td>")
            state = "" if row["comparable"] else tag("conditions differ", "warn")
            symbol = f'<span class="sym">{esc(row["symbol"])}</span> ' if row["symbol"] else ""
            body.append(f'<tr><td class="param">{symbol}{esc(row["parameter"])}</td>{"".join(cells)}'
                        f'<td class="state">{state}</td></tr>')
        matrix(head, body)

with tab_requirements:
    r_left, r_right = st.columns([1.2, 1], vertical_alignment="top")
    text = r_left.text_area(
        "Requirements (one per line)",
        value="drain-source voltage at least 80 V\nRDS(on) <= 30 mΩ\ncontinuous drain current at least 40 A\n"
              "total gate charge <= 70 nC",
        height=128, key="req_text",
    )
    with r_right:
        chosen_req = st.multiselect("Documents", list(by_id), default=list(by_id), format_func=label, key="req_docs")
        check = st.button("Check", type="primary", disabled=not chosen_req)
    if check:
        try:
            with st.spinner("Checking..."):
                st.session_state["requirements"] = api.requirements(text, chosen_req)
        except ApiError as error:
            show_api_error(error)
    result = st.session_state.get("requirements")
    if result:
        assessments = result["assessments"]
        head = ("<tr><th>Requirement</th>"
                + "".join(f'<th>{esc(by_id[a["document_id"]]["original_filename"] if a["document_id"] in by_id else a["title"][:30])}</th>'
                          for a in assessments) + "</tr>")
        body = []
        for index, requirement in enumerate(result["requirements"]):
            error = (f'<span class="sub err">{esc(requirement["parse_error"])}</span>'
                     if requirement["parse_error"] else "")
            cells = []
            for a in assessments:
                c = a["checks"][index] if index < len(a["checks"]) else None
                if c is None:
                    cells.append('<td class="val"><span class="na">-</span></td>')
                    continue
                text_, tone = REQUIREMENT_STATES.get(c["status"], (c["status"], "neutral"))
                cells.append(f'<td class="val req {tone}" title="{esc(c["explanation"])}">{tag(text_, tone)}'
                             f'{value_html(c, c["compared_value"] or "")}</td>')
            body.append(f'<tr><td class="param">{esc(requirement["raw"])}{error}</td>{"".join(cells)}</tr>')
        matrix(head, body)
