"""Stage 9 - Answer generation, citation validation and insufficient-information handling.

Insufficient information is decided by:
1. the retrieval gate: best cosine similarity below RAG_MIN_SCORE, no LLM call;
2. the model: status "insufficient_information" when the sources do not contain the answer.

Citations to non-existent sources are removed; numbers absent from the cited sources are reported as unsupported.
`generation` records how each answer was produced: "llm", "retrieval_gate", "extractive" (no LLM configured) or
"extractive_fallback" (LLM call failed, see `llm_error`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from backend.rag.prompting import PromptBundle
from backend.rag.retrieval import RetrievedChunk
from backend.services.llm_service import LLMClient, LLMError, llm_label

logger = logging.getLogger(__name__)

INSUFFICIENT_INFORMATION_ANSWER = (
    "The indexed documentation does not contain sufficiently relevant information to answer this question. "
    "No answer has been generated to avoid stating unsupported technical information."
)
DECISION_SUPPORT_NOTICE = "Values come from the cited documents; check them against the source pages."

AnswerStatus = Literal["answered", "partial", "insufficient_information"]
GenerationMode = Literal["llm", "extractive", "extractive_fallback", "retrieval_gate"]


class LLMAnswerPayload(BaseModel):
    """Structured output requested from the LLM.

    Field order matters with constrained decoding: the model writes the answer (and its citations) before
    choosing the status, instead of committing to a status before reading the evidence.
    """

    answer: str = Field(description="Answer grounded in the sources, with [S1]-style citations.")
    cited_sources: list[str] = Field(default_factory=list, description="Identifiers of the sources used, e.g. ['S1'].")
    status: AnswerStatus = Field(description="answered, partial or insufficient_information")
    missing_information: str | None = Field(None, description="What the sources do not cover, if anything.")


@dataclass
class Citation:
    source_id: str
    chunk_id: str
    document_id: int
    title: str
    filename: str
    page: int
    source_url: str | None
    excerpt: str
    semantic_score: float | None


@dataclass
class GeneratedAnswer:
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    engine: str
    missing_information: str | None = None
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    generation: GenerationMode = "llm"
    llm_error: str | None = None


_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_NUMBER = re.compile(r"(?<![\w.])[-+±]?\d+(?:[.,]\d+)?(?![\w.]*\d)")


def excerpt(text: str, limit: int = 400) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def _citation(source_id: str, chunk: RetrievedChunk) -> Citation:
    return Citation(source_id, chunk.chunk_id, chunk.document_id, chunk.title, chunk.filename, chunk.page,
                    chunk.source_url, excerpt(chunk.text), chunk.semantic_score)


def cited_ids_in_text(answer: str) -> list[str]:
    ids: list[str] = []
    for group in _CITATION.findall(answer):
        for item in re.split(r"[,;]", group):
            item = item.strip().upper()
            if item not in ids:
                ids.append(item)
    return ids


def _normalize_number(token: str) -> str:
    token = token.replace(",", ".").lstrip("+±")
    try:
        value = float(token)
    except ValueError:
        return token
    return f"{value:g}"


def unsupported_numbers(answer: str, sources: list[RetrievedChunk]) -> list[str]:
    """Numbers stated in the answer that occur in none of the given sources (citation markers excluded)."""
    body = _CITATION.sub(" ", answer)
    available = {_normalize_number(n) for chunk in sources for n in _NUMBER.findall(chunk.text)}
    available |= {_normalize_number(n) for chunk in sources for n in _NUMBER.findall(chunk.title)}
    missing = []
    for token in _NUMBER.findall(body):
        normalized = _normalize_number(token)
        if normalized not in available and normalized not in missing:
            missing.append(normalized)
    return missing


def validate_citations(answer: str, declared: list[str], sources: list[RetrievedChunk]) -> tuple[list[Citation], list[str]]:
    """Keep only citations that point to a provided source. Returns (citations, invalid identifiers)."""
    valid = {f"S{i}": chunk for i, chunk in enumerate(sources, start=1)}
    requested = cited_ids_in_text(answer) + [d.strip().upper() for d in declared]
    citations, invalid, seen = [], [], set()
    for source_id in requested:
        if source_id in seen:
            continue
        seen.add(source_id)
        if source_id in valid:
            citations.append(_citation(source_id, valid[source_id]))
        else:
            invalid.append(source_id)
    citations.sort(key=lambda c: int(c.source_id[1:]))
    return citations, invalid


def insufficient_information(reason: str | None = None, engine: str = "retrieval-gate",
                             generation: GenerationMode = "retrieval_gate") -> GeneratedAnswer:
    return GeneratedAnswer("insufficient_information", INSUFFICIENT_INFORMATION_ANSWER, [], engine,
                           missing_information=reason, generation=generation)


def extractive_answer(sources: list[RetrievedChunk], max_passages: int = 2,
                      llm_error: str | None = None) -> GeneratedAnswer:
    """Answer without an LLM: quote the best passages verbatim with their source and page.

    With `llm_error` the quotes replace a failed LLM call: the answer is labelled `extractive_fallback`, never as
    an LLM answer, and the error is kept for the interface and the evaluation.
    """
    used = sources[:max_passages]
    lines = ["Most relevant passages of the documentation (verbatim quotes, no generative model):"]
    citations = []
    for number, chunk in enumerate(used, start=1):
        lines.append(f"\n**[S{number}] {chunk.title}, page {chunk.page}**\n\n> {excerpt(chunk.text, 700)}")
        citations.append(_citation(f"S{number}", chunk))
    if llm_error:
        return GeneratedAnswer("answered", "\n".join(lines), citations, "extractive-fallback",
                               notes=[f"LLM unavailable ({llm_error}): verbatim passages returned instead of a "
                                      "generated answer."],
                               generation="extractive_fallback", llm_error=llm_error)
    return GeneratedAnswer("answered", "\n".join(lines), citations, "extractive",
                           notes=["No generative model configured: extractive answer."], generation="extractive")


def generate_answer(prompt: PromptBundle, client: LLMClient | None) -> GeneratedAnswer:
    """Call the LLM with the augmented prompt and post-process its structured answer."""
    if not prompt.sources:
        return insufficient_information("No passage was retrieved.")
    if client is None:
        return extractive_answer(prompt.sources)
    try:
        payload = client.generate_json(prompt.user, LLMAnswerPayload, prompt.system)
    except LLMError as exc:
        logger.error("LLM generation failed, extractive fallback returned", extra={"error": str(exc)})
        return extractive_answer(prompt.sources, llm_error=str(exc))
    engine = llm_label(client)
    answer_text = payload.answer.strip()
    if payload.status == "insufficient_information":
        result = insufficient_information(payload.missing_information or answer_text, engine, "llm")
        result.answer = answer_text or INSUFFICIENT_INFORMATION_ANSWER
        return result
    citations, invalid = validate_citations(answer_text, payload.cited_sources, prompt.sources)
    notes = []
    if invalid:
        notes.append(f"Removed citation(s) to non-existent source(s): {', '.join(invalid)}.")
        answer_text = re.sub(r"\[\s*(" + "|".join(map(re.escape, invalid)) + r")\s*\]", "", answer_text)
    if not citations:
        notes.append("The model cited no valid source: the answer must be treated as unverified.")
    cited_chunks = [c for c in prompt.sources if c.chunk_id in {cit.chunk_id for cit in citations}] or prompt.sources
    unsupported = unsupported_numbers(answer_text, cited_chunks)
    if unsupported:
        notes.append(f"Value(s) not found in the cited sources: {', '.join(unsupported)}.")
    return GeneratedAnswer(payload.status, answer_text, citations, engine, payload.missing_information,
                           invalid, unsupported, notes)
