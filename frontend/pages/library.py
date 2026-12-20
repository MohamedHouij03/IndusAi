"""Documents page: import, upload, inspect, re-index and remove documents."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.api_client import ApiError, get_client
from components.ui import (
    CATEGORY_LABELS, alert, category_label, doc_code, empty, esc, flash, fmt_time, kv, page_header, render,
    render_flash, section, show_api_error, status_tag, table,
)

api = get_client()
page_header("library", description="Upload, inspect and manage the indexed PDF documents.")
render_flash()

try:
    documents = api.documents()
except ApiError as error:
    show_api_error(error)
    st.stop()

with st.popover("Add documents", icon=":material/add:"):
    if st.button("Import corpus", width="stretch", key="import_corpus",
                 help="Registers the PDFs downloaded with scripts/download_corpus.py."):
        try:
            result = api.import_corpus()
            message = f"{result['added']} document(s) added; indexing runs in the background."
            if result["problems"]:
                message += " Problems: " + "; ".join(result["problems"])
            flash(message, "warn" if result["problems"] else "ok")
            st.rerun()
        except ApiError as error:
            show_api_error(error)
    with st.form("upload", clear_on_submit=True, border=False):
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        category_choice = st.selectbox("Category", ["auto"] + list(CATEGORY_LABELS),
                                       format_func=lambda c: "Automatic" if c == "auto" else CATEGORY_LABELS[c])
        if st.form_submit_button("Upload and index", type="primary", width="stretch") and uploaded is not None:
            try:
                document = api.upload_document(uploaded.name, uploaded.getvalue(),
                                               None if category_choice == "auto" else category_choice, None)
                flash(f"{document['original_filename']} uploaded; indexing started.")
                st.rerun()
            except ApiError as error:
                show_api_error(error)

if not documents:
    empty("No documents", "Import the corpus or upload a PDF.", "files")
    st.stop()

left, right = st.columns([2, 1], gap="medium")

with left:
    frame = pd.DataFrame([{
        "Ref": doc_code(d["id"]),
        "File": d["original_filename"],
        "Type": category_label(d["category"]),
        "Pages": d["page_count"],
        "Chunks": d["chunk_count"],
        "Status": d["status"],
    } for d in documents])
    selection = st.dataframe(frame, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                             key="lib_table")
    rows = selection.selection.rows if selection and selection.selection else []
    if rows:
        st.session_state["lib_selected"] = documents[rows[0]]["id"]
    selected_id = st.session_state.get("lib_selected")
    if selected_id not in {d["id"] for d in documents}:
        selected_id = documents[0]["id"]
    document = next(d for d in documents if d["id"] == selected_id)
    if any(d["status"] in ("pending", "processing") for d in documents):
        st.button("Refresh status", type="tertiary")

with right:
    render(f'<div class="ia-detail-head"><div class="ia-detail-file">{esc(document["original_filename"])}</div>'
           f'<div class="ia-detail-title">{esc(document["title"])}</div>'
           f'<div class="ia-detail-tags">{status_tag(document["status"])}</div></div>')
    if document["error_message"]:
        alert(document["error_message"], "error")
    render(kv([
        ("Type", category_label(document["category"])),
        ("Manufacturer", document["manufacturer"]),
        ("Pages / tables", f"{document['page_count'] or '-'} / {document['table_count'] or 0}"),
        ("Chunks", document["chunk_count"]),
        ("Indexed", fmt_time(document["indexed_at"])),
    ]))

    a1, a2 = st.columns(2)
    try:
        a1.download_button("PDF", api.document_file(document["id"]), file_name=document["original_filename"],
                           mime="application/pdf", icon=":material/download:", width="stretch")
    except ApiError as error:
        show_api_error(error)
    if a2.button("Re-index", icon=":material/sync:", width="stretch"):
        try:
            api.reindex_document(document["id"])
            flash(f"Re-indexing of {document['original_filename']} started.")
            st.rerun()
        except ApiError as error:
            show_api_error(error)
    with st.expander("Change category or remove"):
        new_category = st.selectbox("Category", list(CATEGORY_LABELS),
                                    index=list(CATEGORY_LABELS).index(document["category"]),
                                    format_func=lambda c: CATEGORY_LABELS[c], key=f"cat_{document['id']}")
        if st.button("Save category", width="stretch", disabled=new_category == document["category"],
                     key=f"save_cat_{document['id']}"):
            try:
                api.update_document(document["id"], {"category": new_category})
                flash("Category updated; the document is re-indexed.")
                st.rerun()
            except ApiError as error:
                show_api_error(error)
        confirm = st.checkbox("Confirm removal (file, vectors and extractions)", key=f"confirm_{document['id']}")
        if st.button("Remove", icon=":material/delete:", disabled=not confirm, width="stretch",
                     key=f"remove_{document['id']}"):
            try:
                api.delete_document(document["id"])
                flash(f"{document['original_filename']} removed.", "info")
                st.session_state.pop("lib_selected", None)
                st.rerun()
            except ApiError as error:
                show_api_error(error)

if document["status"] == "indexed":
    section("Content", None, document["original_filename"])
    tab_text, tab_tables = st.tabs(["Text", "Tables"])
    with tab_text:
        s1, s2 = st.columns([1, 2.2], vertical_alignment="bottom")
        stage = s1.segmented_control("Stage", ["preprocessed", "raw"], default="preprocessed", key="lib_stage",
                                     format_func=lambda s: "Indexed" if s == "preprocessed" else "Raw") or "preprocessed"
        try:
            text = api.document_text(document["id"], stage)
        except ApiError as error:
            show_api_error(error)
            st.stop()
        page_numbers = [p["page"] for p in text["pages"]]
        if page_numbers:
            page = s2.select_slider("Page", options=page_numbers, value=page_numbers[min(2, len(page_numbers) - 1)],
                                    key=f"lib_page_{document['id']}")
            page_data = next(p for p in text["pages"] if p["page"] == page)
            st.code(page_data["text"] or "(empty page)", language=None, wrap_lines=True, height=360)
        else:
            empty("No text extracted")
    with tab_tables:
        try:
            tables = api.document_tables(document["id"])
        except ApiError as error:
            show_api_error(error)
            st.stop()
        if not tables:
            empty("No table detected")
        for item in tables[:30]:
            width = len(item["header"])
            header = [(h or f"col{i + 1}", "") for i, h in enumerate(item["header"])]
            rows = [[esc(c) for c in (r + [""] * (width - len(r)))[:width]] for r in item["rows"]]
            render(f'<div class="ia-table-caption">Page {item["page"]} - {esc(item["caption"] or "Table")}</div>'
                   + table(header, rows, "compact", max_height=320))
elif document["status"] in ("pending", "processing"):
    alert("Indexing in progress.", "info")
