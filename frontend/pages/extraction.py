"""Extraction page: source page on the left, extracted fields (editable, with their evidence check) on the right."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.api_client import ApiError, get_client
from components.ui import (
    alert, document_label, empty, flash, fmt_time, kv, page_header, panel_label, render, render_flash, section,
    show_api_error, status_tag, tag,
)

api = get_client()
page_header("extraction", description="Extract specifications from a document, then review and approve them.")
render_flash()

SCALAR_FIELDS = {
    "document_title": "Document title", "manufacturer": "Manufacturer", "equipment_name": "Equipment",
    "model_reference": "Model reference", "document_version": "Version", "publication_date": "Publication date",
    "report_reference": "Report reference", "intervention_date": "Intervention date",
    "inspection_date": "Inspection date",
}
SPEC_COLUMNS = ["symbol", "parameter", "value_min", "value_typ", "value_max", "value", "unit", "conditions",
                "variant", "page", "table"]
EVIDENCE_HELP = ("verified: found on the cited page / found elsewhere: found on another page / "
                 "not found: absent from the document text / metadata: from the PDF properties")


@st.cache_data(show_spinner=False, max_entries=64)
def page_png(document_id: int, page: int, stamp: str) -> bytes:
    return api.page_image(document_id, page, zoom=1.6)


def clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return None
    return value


try:
    documents = [d for d in api.documents() if d["status"] == "indexed"]
except ApiError as error:
    show_api_error(error)
    st.stop()
if not documents:
    empty("No indexed document", "Import or upload documents first.", "scan-text")
    st.stop()

c_doc, c_engine, c_run = st.columns([3.6, 1.3, 1.1], vertical_alignment="bottom")
document_id = c_doc.selectbox("Document", [d["id"] for d in documents], key="ex_doc",
                              format_func=lambda i: document_label(next(d for d in documents if d["id"] == i)))
engine = c_engine.selectbox("Engine", ["auto", "rules", "hybrid", "llm"], key="ex_engine",
                            help="rules: tables and keywords; llm: model only; hybrid: rules, then the LLM fills "
                                 "empty fields; auto: hybrid if an LLM is configured.")
if c_run.button("Run", type="primary", width="stretch"):
    with st.spinner("Extracting..."):
        try:
            api.run_extraction(document_id, engine)
            flash("Extraction finished.")
            st.rerun()
        except ApiError as error:
            show_api_error(error)
document = next(d for d in documents if d["id"] == document_id)

try:
    extractions = api.extractions(document_id)
except ApiError as error:
    show_api_error(error)
    st.stop()
current = extractions[0] if extractions else None

left, right = st.columns([1, 1.25], gap="medium")

with left:
    pages_total = document["page_count"] or 1
    page = st.number_input("Page", min_value=1, max_value=pages_total, step=1, key=f"ex_page_{document_id}")
    try:
        st.image(page_png(document["id"], int(page), document["indexed_at"] or ""), width="stretch")
    except ApiError as error:
        show_api_error(error)

with right:
    if current is None:
        empty("No extraction yet", "Choose an engine and run the extraction.", "scan-text")
        st.stop()
    evidence = current.get("evidence_check") or {}
    approved = current["status"] == "approved"
    editable = current["status"] == "draft"
    draft = current["draft"]
    data = current["validated"] if approved and current.get("validated") else draft

    section(f"Extraction #{current['id']}", None, f"{current['engine']} / {current['processing_ms']} ms")
    render('<div class="ia-ex-meta">' + status_tag(current["status"]) + " "
           + " ".join(tag(f"{k.replace('_', ' ')} {v}", {"verified": "ok", "not_found": "error",
                                                         "found_elsewhere": "info"}.get(k, "neutral"))
                      for k, v in evidence.get("summary", {}).items()) + "</div>")
    for item in current.get("notes") or []:
        alert(item, "warn")

    corrected: dict = {"category": data.get("category")}
    field_status = evidence.get("fields", {})

    panel_label("Document information")
    for key in [k for k in SCALAR_FIELDS if k in data]:
        f_value, f_check = st.columns([4, 1], vertical_alignment="bottom")
        value = f_value.text_input(SCALAR_FIELDS[key], value=data.get(key) or "", disabled=not editable,
                                   key=f"{current['id']}_{key}")
        corrected[key] = value.strip() or None
        check = field_status.get(key)
        f_check.html(f'<div class="ia-field-ev">{status_tag(check) if check else ""}</div>')

    list_fields = sorted((k for k, v in data.items() if isinstance(v, list)),
                         key=lambda k: (not data.get(k), k not in ("specifications", "measurements")))
    if list_fields:
        panel_label("Specifications and statements")
        tabs = st.tabs([f"{k.replace('_', ' ').capitalize()} ({len(data.get(k) or [])})" for k in list_fields])
        for key, tab in zip(list_fields, tabs):
            with tab:
                items = data.get(key) or []
                statuses = evidence.get("items", {}).get(key, [])
                columns = (SPEC_COLUMNS + ["evidence"] if key in ("specifications", "measurements")
                           else ["text", "page", "evidence"])
                frame = pd.DataFrame(items, columns=columns) if items else pd.DataFrame(columns=columns)
                frame.insert(0, "check", (statuses + [""] * len(frame))[:len(frame)])
                edited = st.data_editor(
                    frame, hide_index=True, width="stretch", height=min(36 + 35 * max(len(frame), 1), 386),
                    num_rows="dynamic" if editable else "fixed", disabled=not editable or ["check"],
                    key=f"{current['id']}_{key}",
                    column_config={"check": st.column_config.TextColumn("check", width=88, help=EVIDENCE_HELP),
                                   "page": st.column_config.NumberColumn("page", min_value=1, step=1, width=52)})
                cleaned = []
                for record in edited.drop(columns=["check"]).to_dict("records"):
                    record = {k: clean(v) for k, v in record.items()}
                    if record.get("page") is not None:
                        record["page"] = int(record["page"])
                    if any(v is not None for v in record.values()):
                        cleaned.append(record)
                corrected[key] = cleaned

    panel_label("Review")
    if editable:
        reviewer_note = st.text_input("Note (optional)", key=f"note_{current['id']}")
        approve_col, reject_col, _ = st.columns([1, 1, 1.4])
        if approve_col.button("Approve", type="primary", width="stretch"):
            try:
                result = api.approve_extraction(current["id"], corrected, reviewer_note or None)
                fields = result.get("corrected_fields") or []
                flash("Approved" + (f" with corrections in: {', '.join(fields)}." if fields else "."))
                st.rerun()
            except ApiError as error:
                show_api_error(error)
        if reject_col.button("Reject", width="stretch"):
            try:
                api.reject_extraction(current["id"], reviewer_note or None)
                flash("Extraction rejected.", "info")
                st.rerun()
            except ApiError as error:
                show_api_error(error)
    else:
        render(kv([
            ("Decision", current["status"]),
            ("Reviewed", fmt_time(current["reviewed_at"])),
            ("Corrected fields", ", ".join(current.get("corrected_fields") or []) or "none"),
            ("Note", current.get("reviewer_note")),
        ], text_keys={"Note", "Corrected fields"}))
