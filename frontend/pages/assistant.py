"""Assistant page: question history, answers with citations and the retrieved sources of each answer."""

from __future__ import annotations

import datetime as dt
import re

import streamlit as st

from components.api_client import ApiError, get_client
from components.ui import (
    doc_code, empty, esc, fmt_score, page_header, panel_label, render, score_bar, section,
    show_api_error, status_tag, tag,
)

api = get_client()
page_header("assistant", description="Ask questions about the indexed documents. Answers cite their sources.")

EXAMPLES = [
    "What is the maximum drain-source voltage of the STP40NF10?",
    "What is the maximum static drain-source on-resistance of the STP60NF06 and under which test conditions?",
    "Compare the continuous drain current at TC = 25 °C of the STP16NF06 and of the STP60NF06.",
    "What is the MTBF of the STP60NF06?",
]
STATUS_CLASS = {"answered": "answered", "partial": "partial", "insufficient_information": "abstain"}

history: list[dict] = st.session_state.setdefault("rag_history", [])

GENERATION_TAGS = {
    "llm": ("LLM answer", "ok"),
    "retrieval_gate": ("abstained before generation", "info"),
    "extractive": ("extractive, no LLM", "neutral"),
    "extractive_fallback": ("LLM failed: extractive fallback", "error"),
}


def generation_tag(response: dict) -> str:
    """How the answer was produced: an extractive fallback must never look like an LLM answer."""
    label, tone = GENERATION_TAGS.get(response.get("generation", ""), (None, None))
    return f" {tag(label, tone)}" if label else ""


# -- formatting helpers ------------------------------------------------------------------------------------------------
def source_label(source_id: str) -> str:
    match = re.fullmatch(r"S(\d+)", source_id or "")
    return f"S{int(match.group(1)):02d}" if match else source_id


def answer_html(text: str) -> str:
    """Escape the answer, then apply the small subset of markdown the generator uses (bold, quotes, bullets)
    and turn [S1] markers into source chips."""
    blocks, quote, items = [], [], []

    def inline(line: str) -> str:
        line = esc(line)
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        return re.sub(r"\[(S\d+)\]", lambda m: f'<span class="ia-cite">{source_label(m.group(1))}</span>', line)

    def flush() -> None:
        if quote:
            blocks.append(f'<blockquote>{"<br>".join(quote)}</blockquote>')
            quote.clear()
        if items:
            blocks.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")
            items.clear()

    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith(">"):
            if items:
                flush()
            quote.append(inline(line.lstrip("> ")))
        elif re.match(r"^[-*] ", line):
            if quote:
                flush()
            items.append(inline(line[2:]))
        elif not line:
            flush()
        else:
            flush()
            blocks.append(f"<p>{inline(line)}</p>")
    flush()
    return "".join(blocks)


def ref_head(source: str, filename: str, page: int) -> str:
    return f'<div class="ia-ref-head"><span><span class="id">[{esc(source)}]</span>{esc(filename.upper())} — PAGE {page:02d}</span></div>'


# -- data for the filters -------------------------------------------------------------------------------------------
try:
    documents = [d for d in api.documents() if d["status"] == "indexed"]
except ApiError as error:
    show_api_error(error)
    st.stop()

settings_col, conversation_col, evidence_col = st.columns([0.82, 2.05, 1.38], gap="medium")

# ================================================================== settings
with settings_col:
    with st.container(key="as_settings"):
        panel_label("Retrieval")
        top_k = st.slider("Top-k", 1, 10, 5, help="Number of chunks retrieved and given to the model.", key="as_topk")
        mode = st.selectbox("Method", ["hybrid", "semantic", "keyword"], key="as_mode",
                            help="semantic: embeddings; keyword: BM25; hybrid: reciprocal rank fusion of both.")
        task = st.selectbox("Task", ["qa", "maintenance"], key="as_task",
                            format_func=lambda t: "Question answering" if t == "qa" else "Maintenance assistance")
        diagnostic = st.toggle("Diagnostic mode", value=True, key="as_diag",
                               help="Show every retrieved chunk with its scores, the latency and the prompt.")
        selected_docs = st.multiselect("Documents", [d["id"] for d in documents], key="as_docs", placeholder="All documents",
                                       format_func=lambda i: f'{doc_code(i)} {next(d["original_filename"] for d in documents if d["id"] == i)}')
        panel_label("Examples")
        pending = None
        for index, example in enumerate(EXAMPLES):
            if st.button(example, key=f"as_ex_{index}", type="tertiary", width="stretch"):
                pending = example
        if history:
            st.button("Clear history", key="as_clear", width="stretch",
                      on_click=lambda: (history.clear(), st.session_state.pop("as_focus", None)))

# ================================================================== conversation
turns = [(index, history[index - 1]["content"], message) for index, message in enumerate(history)
         if message["role"] == "assistant" and index > 0]

with conversation_col:
    question = st.chat_input("Ask a question about the documents", key="as_input") or pending
    if question:
        previous = [{"role": m["role"], "content": m["content"]} for m in history]
        with st.spinner("Searching the documents..."):
            try:
                response = api.ask({
                    "question": question, "top_k": top_k, "retrieval_mode": mode, "task": task,
                    "document_ids": selected_docs or None,
                    "history": previous[-6:], "include_prompt": diagnostic,
                })
                asked = dt.datetime.now().strftime("%H:%M:%S")
                history.append({"role": "user", "content": question, "time": asked})
                history.append({"role": "assistant", "content": response["answer"], "response": response, "time": asked})
                st.session_state["as_focus"] = len(history) - 1
                st.rerun()
            except ApiError as error:
                show_api_error(error)

    if not turns:
        empty("No question yet", "", "message-square-text")
    focus = st.session_state.get("as_focus", turns[-1][0] if turns else None)
    with st.container(key="as_log"):
        for number, (index, asked, message) in reversed(list(enumerate(turns, start=1))):  # newest first
            response = message["response"]
            klass = STATUS_CLASS.get(response["status"], "")
            notes = "".join(f'<div class="ia-a-note">{esc(n)}</div>' for n in response["notes"])
            if response.get("unsupported_numbers"):
                notes += (f'<div class="ia-a-note">Numbers not found in the cited sources: '
                          f'<span class="mono">{esc(", ".join(response["unsupported_numbers"]))}</span></div>')
            missing = ""
            if response.get("missing_information") and response["status"] != "answered":
                missing = f'<div class="ia-missing"><b>NOT IN THE DOCUMENTATION</b>&nbsp; {esc(response["missing_information"])}</div>'
            sources = " ".join(f'<span class="ia-cite">{source_label(c["source_id"])}</span>' for c in response["citations"])
            selected = " focus" if index == focus else ""
            render(
                f'<div class="ia-turn{selected}">'
                f'<div class="ia-q-head"><span class="ia-amber">Q-{number:02d}</span><span>{esc(message.get("time", ""))}</span></div>'
                f'<div class="ia-q-text">{esc(asked)}</div>'
                f'<div class="ia-a {klass}"><div class="ia-a-head">{status_tag(response["status"])}{generation_tag(response)}'
                f'<span>{response["timings_ms"].get("total", 0):.0f} ms</span></div>'
                f'<div class="ia-a-text">{answer_html(response["answer"])}</div>{missing}{notes}'
                f'<div class="ia-a-foot"><span>Sources {sources or "none"}</span></div></div></div>'
            )
            if index != focus:
                st.button(f"Show sources of Q-{number:02d}", key=f"as_focus_{index}", type="tertiary",
                          on_click=st.session_state.__setitem__, args=("as_focus", index))

# ================================================================== evidence
with evidence_col:
    focused = next(((n, a, m) for n, (i, a, m) in enumerate(turns, start=1) if i == focus), None)
    section("Sources", None, f"Q-{focused[0]:02d}" if focused else None)
    if not focused:
        empty("No sources yet", "", "file-text")
    else:
        number, asked, message = focused
        response = message["response"]
        by_chunk = {hit["chunk_id"]: hit for hit in response["retrieved"]}
        cited = {c["chunk_id"] for c in response["citations"]}
        with st.container(key="as_evidence"):
            if response["citations"]:
                for citation in response["citations"]:
                    hit = by_chunk.get(citation["chunk_id"], {})
                    link = (f'<a href="{esc(citation["source_url"])}#page={citation["page"]}" target="_blank" rel="noopener">'
                            "OPEN ORIGINAL</a>" if citation["source_url"] else "")
                    render(f'<div class="ia-ref cited">{ref_head(source_label(citation["source_id"]), citation["filename"], citation["page"])}'
                           f'<div class="ia-ref-scores"><span>COSINE</span>{score_bar(citation["semantic_score"])}'
                           + (f'<span>BM25</span><span class="mono">{fmt_score(hit.get("keyword_score"), 2)}</span>' if hit.get("keyword_score") is not None else "")
                           + f'</div><div class="ia-ref-text">{esc(citation["excerpt"])}</div>{link}</div>')
            elif response["status"] == "insufficient_information":
                render(f'<div class="ia-note">No passage cited (best cosine {fmt_score(response["best_score"])}, '
                       f'gate {response["threshold"]}).</div>')
            if response.get("invalid_citations"):
                render(f'<div class="ia-a-note">Citations not matching a retrieved source were removed: '
                       f'<span class="mono">{esc(", ".join(response["invalid_citations"]))}</span></div>')
            if response.get("flagged_injections"):
                render(f'<div class="ia-a-note">Instruction-like text neutralized in the sources: '
                       f'{esc(" | ".join(response["flagged_injections"]))}</div>')

            if diagnostic:
                panel_label("Diagnostics")
                timings = response["timings_ms"]
                render('<div class="ia-diag">'
                       + "".join(f'<div><span>{esc(k.upper())}</span><b>{v:.0f} ms</b></div>' for k, v in timings.items())
                       + f'</div><div class="ia-note">Query <span class="mono">{esc(response["retrieval_query"])}</span>'
                       + (" / context truncated" if response.get("context_truncated") else "") + "</div>")
                for hit in response["retrieved"]:
                    if hit["chunk_id"] in cited:
                        continue
                    render(f'<div class="ia-ref dim">{ref_head(f'#{hit["rank"]}', hit["filename"], hit["page"])}'
                           f'<div class="ia-ref-scores"><span>COSINE</span>{score_bar(hit["semantic_score"])}'
                           + (f'<span>BM25</span><span class="mono">{fmt_score(hit["keyword_score"], 2)}</span>' if hit["keyword_score"] is not None else "")
                           + (f'<span>RRF</span><span class="mono">{fmt_score(hit["fused_score"], 4)}</span>' if hit["fused_score"] is not None else "")
                           + (" " + tag("table", "info") if hit["contains_table"] else "")
                           + f'</div><div class="ia-ref-text">{esc(hit["text"][:420])}{"..." if len(hit["text"]) > 420 else ""}</div></div>')
                if response.get("prompt"):
                    with st.expander("Prompt sent to the model"):
                        st.code(response["prompt"], language=None, wrap_lines=True, height=320)
