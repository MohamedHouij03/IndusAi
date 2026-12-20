"""Evaluate the IndusAI RAG pipeline on the corpus.

Compares a plain-text, semantic-only baseline with table-aware parsing and hybrid (semantic + BM25) retrieval:
  1. checks the dataset labels against the PDF text and stops if one is wrong;
  2. indexes the corpus in a separate evaluation store, once per parsing mode;
  3. retrieval metrics per configuration: Hit@k, Recall@k, Precision@k, MRR;
  4. answer metrics with the configured LLM: key-fact correctness, citation precision, abstention, unsupported numbers;
  5. optional LLM-as-judge scores (--judge), reported separately;
  6. writes evaluation/results/ (rag_experiments.json, academic_tests.json, CSV files, PNG charts).

Each answer records its `generation` mode. If an LLM is configured and one answer falls back to extractive quotes,
the run stops without writing results (unless --allow-unreachable-llm).

Usage:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --skip-answers
    python scripts/evaluate_rag.py --llm gemini --judge gemini
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field  # noqa: E402

from backend.config import get_settings  # noqa: E402
from backend.rag.chunking import DocumentMeta  # noqa: E402
from backend.rag.embeddings import load_embedder  # noqa: E402
from backend.rag.loading import load_corpus_documents  # noqa: E402
from backend.rag.parsing import open_pdf  # noqa: E402
from backend.rag.pipeline import RagPipeline  # noqa: E402
from backend.rag.vector_store import VectorStore, collection_name  # noqa: E402
from backend.services.llm_service import LLMError, build_llm_client, llm_label  # noqa: E402

DATASET = ROOT / "evaluation" / "datasets" / "rag_questions.json"
RESULTS = ROOT / "evaluation" / "results"

CONFIGS = {
    "baseline_text_semantic": {"parsing_mode": "text", "retrieval_mode": "semantic",
                               "label": "Baseline: plain text + semantic"},
    "text_hybrid": {"parsing_mode": "text", "retrieval_mode": "hybrid", "label": "Plain text + hybrid"},
    "table_aware_semantic": {"parsing_mode": "table_aware", "retrieval_mode": "semantic",
                             "label": "Table-aware + semantic"},
    "table_aware_keyword": {"parsing_mode": "table_aware", "retrieval_mode": "keyword",
                            "label": "Table-aware + BM25 only"},
    "table_aware_hybrid": {"parsing_mode": "table_aware", "retrieval_mode": "hybrid",
                           "label": "Table-aware + hybrid (IndusAI default)"},
}
DEFAULT_ANSWER_CONFIGS = ["baseline_text_semantic", "table_aware_semantic", "table_aware_hybrid"]


class GenerationFailure(RuntimeError):
    """An answer of an LLM run was produced by the extractive fallback."""


def check_generation(response, question_id: str, strict: bool) -> None:  # noqa: ANN001
    generated = response.generated
    if strict and generated.generation == "extractive_fallback":
        raise GenerationFailure(f"{question_id}: the LLM call failed ({generated.llm_error}); the answer fell back to "
                                "extractive quotes.")


def generation_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["generation"]] = counts.get(row["generation"], 0) + 1
    return counts


# --------------------------------------------------------------------------------------------- matching
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").replace("µ", "μ").replace("–", "-").replace("−", "-")
    return re.sub(r"\s+", " ", text).lower()


def fact_pattern(fact: str) -> re.Pattern:
    fact = normalize(fact).strip()
    body = r"\s*".join(re.escape(part) for part in fact.split(" "))
    if fact[:1].isdigit():
        body = r"(?<![\d.])" + body
    if fact[-1:].isdigit():
        body += r"(?!\d|\.\d)"
    return re.compile(body)


def contains_fact(text: str, alternatives: list[str]) -> bool:
    normalized = normalize(text)
    return any(fact_pattern(alt).search(normalized) for alt in alternatives)


def contains_term(text: str, term: str) -> bool:
    if re.fullmatch(r"\w[\w ]*", term):
        return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", normalize(text)) is not None
    return term.lower() in normalize(text)


# --------------------------------------------------------------------------------------------- dataset
def page_texts(documents) -> dict[str, list[str]]:  # noqa: ANN001
    texts = {}
    for document in documents:
        with open_pdf(document.data, 1000) as pdf:
            texts[document.filename] = [page.get_text() for page in pdf]
    return texts


def validate_dataset(questions: list[dict], texts: dict[str, list[str]]) -> list[str]:
    """Each key fact must occur on one of the labelled pages; unanswerable terms must be absent everywhere."""
    errors = []
    corpus = "\n".join("\n".join(pages) for pages in texts.values())
    for q in questions:
        if q.get("unanswerable"):
            errors += [f"{q['id']}: '{t}' occurs in the corpus" for t in q["absent_terms"] if contains_term(corpus, t)]
            continue
        labelled = []
        for group in q["relevant"]:
            if group["document"] not in texts:
                errors.append(f"{q['id']}: unknown document {group['document']}")
                continue
            pages = texts[group["document"]]
            labelled += [pages[p - 1] for p in group["pages"] if 1 <= p <= len(pages)]
        for alternatives in q["key_facts"]:
            if not any(contains_fact(text, alternatives) for text in labelled):
                errors.append(f"{q['id']}: key fact {alternatives} not found on the labelled pages")
    return errors


# --------------------------------------------------------------------------------------------- indexing
def build_pipelines(settings, documents, parsing_modes: set[str], store_dir: Path, reindex: bool) -> dict[str, RagPipeline]:  # noqa: ANN001
    embedder = load_embedder(settings)
    pipelines = {}
    for mode in sorted(parsing_modes):
        store = VectorStore(store_dir, collection_name(mode, embedder.name))
        pipeline = RagPipeline(settings, embedder=embedder, store=store, parsing_mode=mode)
        existing = store.count_by_document()
        for document_id, document in enumerate(documents, start=1):
            if existing.get(document_id) and not reindex:
                continue
            meta = DocumentMeta(document_id=document_id, document_key=document.document_key, filename=document.filename,
                                title=document.title, category=str(document.category or "technical_datasheet"),
                                source_url=document.source_url, manufacturer=document.manufacturer)
            report = pipeline.index_document(document.data, meta)
            print(f"  indexed {document.filename} [{mode}]: {report.chunk_count} chunks, {report.table_count} tables, "
                  f"{sum(report.timings_ms.values()) / 1000:.1f} s")
        print(f"  {mode}: {store.count()} chunks in the evaluation index")
        pipelines[mode] = pipeline
    return pipelines


# --------------------------------------------------------------------------------------------- retrieval
def relevant_groups(question: dict) -> list[set[tuple[str, int]]]:
    return [{(g["document"], p) for p in g["pages"]} for g in question["relevant"]]


def retrieval_scores(hits, question: dict, ks: list[int]) -> dict:  # noqa: ANN001
    groups = relevant_groups(question)
    relevant_any = set().union(*groups) if groups else set()
    keys = [(h.filename, h.page) for h in hits]
    scores = {}
    for k in ks:
        top = keys[:k]
        satisfied = sum(1 for g in groups if any(key in g for key in top))
        scores[f"hit@{k}"] = float(satisfied > 0)
        scores[f"recall@{k}"] = satisfied / len(groups)
        scores[f"precision@{k}"] = sum(1 for key in top if key in relevant_any) / max(len(top), 1)
    first = next((rank for rank, key in enumerate(keys, start=1) if key in relevant_any), None)
    scores["mrr"] = 1 / first if first else 0.0
    return scores


def evaluate_retrieval(pipelines, questions, ks: list[int], configs: list[str]) -> tuple[dict, list[dict], dict]:  # noqa: ANN001
    answerable = [q for q in questions if not q.get("unanswerable")]
    metrics, rows, best_scores = {}, [], {}
    depth = max(ks)
    for name in configs:
        config = CONFIGS[name]
        pipeline = pipelines[config["parsing_mode"]]
        per_question, latencies = [], []
        best_scores[name] = {"answerable": [], "unanswerable": []}
        for q in questions:
            start = time.perf_counter()
            hits = pipeline.retrieve(q["question"], depth, config["retrieval_mode"])
            latencies.append((time.perf_counter() - start) * 1000)
            semantic = [h.semantic_score for h in hits if h.semantic_score is not None]
            best_scores[name]["unanswerable" if q.get("unanswerable") else "answerable"].append(
                round(max(semantic), 4) if semantic else None)
            if q.get("unanswerable"):
                continue
            scores = retrieval_scores(hits, q, ks)
            per_question.append(scores)
            rows.append({"config": name, "id": q["id"], "type": q["type"], **{k: round(v, 3) for k, v in scores.items()},
                         "top_pages": "; ".join(f"{h.filename}:p{h.page}" for h in hits[:5])})
        metrics[name] = {key: round(statistics.mean(s[key] for s in per_question), 3) for key in per_question[0]}
        metrics[name]["questions"] = len(answerable)
        metrics[name]["mean_latency_ms"] = round(statistics.mean(latencies), 1)
        metrics[name]["label"] = config["label"]
        print(f"  {name:<24} " + "  ".join(f"{k} {v}" for k, v in metrics[name].items() if k != "label"))
    return metrics, rows, best_scores


# --------------------------------------------------------------------------------------------- answers
class JudgeVerdict(BaseModel):
    faithfulness: float = Field(description="1 if every claim of the answer is supported by the sources, 0.5 if mostly, 0 otherwise")
    correctness: float = Field(description="1 if the answer matches the reference answer, 0.5 if partially, 0 otherwise")
    explanation: str = Field(description="One sentence")


JUDGE_PROMPT = """You grade an answer produced by a retrieval-augmented assistant over technical datasheets.
Question: {question}
Reference answer (written by a human from the datasheet): {expected}
Sources given to the assistant:
{sources}
Assistant answer: {answer}
Grade faithfulness to the sources and correctness against the reference. An honest statement that the
information is not available is correct when the reference says it is not documented."""


def citation_keys(response) -> list[tuple[str, int]]:  # noqa: ANN001
    return [(c.filename, c.page) for c in response.generated.citations]


def evaluate_answers(pipelines, questions, configs: list[str], client, top_k: int, judge,  # noqa: ANN001
                     strict: bool = True) -> tuple[dict, list[dict]]:
    metrics, rows = {}, []
    for name in configs:
        config = CONFIGS[name]
        pipeline = pipelines[config["parsing_mode"]]
        results = []
        for q in questions:
            response = pipeline.ask(q["question"], client, top_k=top_k, mode=config["retrieval_mode"])
            check_generation(response, f"{name}/{q['id']}", strict)
            unanswerable = bool(q.get("unanswerable"))
            abstained = response.status == "insufficient_information"
            cited = citation_keys(response)
            groups = relevant_groups(q)
            relevant_any = set().union(*groups) if groups else set()
            if unanswerable:
                correct = abstained
                citation_precision = None
            else:
                correct = (not abstained) and all(contains_fact(response.answer, alt) for alt in q["key_facts"])
                citation_precision = (sum(1 for c in cited if c in relevant_any) / len(cited)) if cited else 0.0
            retrieval_hit = any(key in relevant_any for key in ((h.filename, h.page) for h in response.retrieved))
            row = {
                "config": name, "id": q["id"], "type": q["type"], "question": q["question"],
                "expected_answer": q["expected_answer"], "status": response.status, "answer": response.answer,
                "answer_correct": correct, "abstained": abstained, "unanswerable": unanswerable,
                "retrieval_hit": None if unanswerable else retrieval_hit,
                "citations": "; ".join(f"{d}:p{p}" for d, p in cited),
                "citation_precision": None if citation_precision is None else round(citation_precision, 3),
                "citations_all_relevant": None if unanswerable else bool(cited) and citation_precision == 1.0,
                "unsupported_numbers": ", ".join(response.generated.unsupported_numbers),
                "engine": response.generated.engine, "generation": response.generated.generation,
                "llm_error": response.generated.llm_error, "best_similarity": response.best_score,
                "latency_ms": response.timings_ms.get("total"),
            }
            if judge is not None and response.prompt is not None:
                context = response.prompt.user.split("Question:", 1)[0][-7000:]
                try:
                    verdict = judge.generate_json(JUDGE_PROMPT.format(question=q["question"], expected=q["expected_answer"],
                                                                      sources=context, answer=response.answer),
                                                  JudgeVerdict, "You are a strict, impartial grader.")
                    row.update(judge_faithfulness=verdict.faithfulness, judge_correctness=verdict.correctness,
                               judge_explanation=verdict.explanation)
                except LLMError as error:
                    row["judge_explanation"] = f"judge error: {error}"
            results.append((q, response, row))
            rows.append(row)
            print(f"  {name:<24} {q['id']:<4} {response.status:<25} {response.generated.generation:<15} "
                  f"correct={correct!s:<5} cites={row['citations'] or '-'} {row['latency_ms']:.0f} ms")
        answerable = [r for q, _, r in results if not r["unanswerable"]]
        unanswerable = [r for q, _, r in results if r["unanswerable"]]
        answered = [r for r in answerable if not r["abstained"]]
        summary = {
            "label": config["label"],
            "questions": len(results),
            "answer_accuracy": round(sum(r["answer_correct"] for r in answerable) / len(answerable), 3),
            "false_abstention_rate": round(sum(r["abstained"] for r in answerable) / len(answerable), 3),
            "abstention_accuracy": round(sum(r["abstained"] for r in unanswerable) / max(len(unanswerable), 1), 3),
            "citation_precision": round(statistics.mean(r["citation_precision"] for r in answered), 3) if answered else 0.0,
            "answers_with_citation": round(sum(bool(r["citations"]) for r in answered) / max(len(answered), 1), 3),
            "answers_with_unsupported_numbers": round(sum(bool(r["unsupported_numbers"]) for r in answered)
                                                      / max(len(answered), 1), 3),
            "overall_accuracy": round(sum(row["answer_correct"] for _, _, row in results) / len(results), 3),
            "mean_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows if r["config"] == name), 1),
            "generation": generation_counts([r for _, _, r in results]),
        }
        judged = [r for _, _, r in results if "judge_faithfulness" in r]
        if judged:
            summary["judge_faithfulness"] = round(statistics.mean(r["judge_faithfulness"] for r in judged), 3)
            summary["judge_correctness"] = round(statistics.mean(r["judge_correctness"] for r in judged), 3)
        metrics[name] = summary
        print(f"  => {name}: " + ", ".join(f"{k} {v}" for k, v in summary.items() if k != "label"))
    return metrics, rows


def academic_tests(pipeline, questions, client, top_k: int, mode: str, strict: bool = True) -> list[dict]:  # noqa: ANN001
    tests = []
    for q in [q for q in questions if q.get("academic")]:
        response = pipeline.ask(q["question"], client, top_k=top_k, mode=mode)
        check_generation(response, q["id"], strict)
        groups = relevant_groups(q)
        relevant_any = set().union(*groups) if groups else set()
        cited = citation_keys(response)
        unanswerable = bool(q.get("unanswerable"))
        abstained = response.status == "insufficient_information"
        if unanswerable:
            answer_correct = abstained
            citation_correct = not cited
            retrieval_hit = None
        else:
            answer_correct = (not abstained) and all(contains_fact(response.answer, alt) for alt in q["key_facts"])
            citation_correct = bool(cited) and all(c in relevant_any for c in cited)
            retrieval_hit = any((h.filename, h.page) in relevant_any for h in response.retrieved)
        tests.append({
            "id": q["id"], "type": q["type"], "question": q["question"], "expected_answer": q["expected_answer"],
            "expected_sources": [{"document": g["document"], "page": g["pages"][0]} for g in q["relevant"]],
            "status": response.status, "answer": response.answer,
            "citations": [{"document": d, "page": p} for d, p in cited],
            "retrieval_hit": retrieval_hit, "citation_correct": citation_correct, "answer_correct": answer_correct,
            "unsupported_information": response.generated.unsupported_numbers,
            "missing_information": response.generated.missing_information,
            "best_similarity": response.best_score, "threshold": response.threshold,
            "latency_ms": response.timings_ms.get("total"), "timings_ms": response.timings_ms,
            "engine": response.generated.engine, "generation": response.generated.generation,
            "llm_error": response.generated.llm_error,
            "retrieved": [{"rank": h.rank, "document": h.filename, "page": h.page, "chunk_id": h.chunk_id,
                           "cosine_similarity": h.semantic_score, "bm25": h.keyword_score, "rrf": h.fused_score,
                           "relevant": (h.filename, h.page) in relevant_any} for h in response.retrieved],
        })
        print(f"  {q['id']}: {response.status} | {response.generated.generation} | correct={answer_correct} | citations={cited} | {response.answer[:140]}")
    return tests


# --------------------------------------------------------------------------------------------- output
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def charts(retrieval: dict, answers: dict, best_scores: dict, threshold: float, ks: list[int], directory: Path) -> list[str]:
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("matplotlib not installed: charts skipped (pip install -r requirements.txt)")
        return []
    directory.mkdir(parents=True, exist_ok=True)
    palette = ["#9AA5B1", "#7B8794", "#2F5D8A", "#52606D", "#1B2A41"]
    written = []

    names = list(retrieval)
    keys = [f"recall@{k}" for k in ks] + ["mrr"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(names)
    for index, name in enumerate(names):
        ax.bar([x + index * width for x in range(len(keys))], [retrieval[name][k] for k in keys], width,
               label=retrieval[name]["label"], color=palette[index % len(palette)])
    ax.set_xticks([x + width * (len(names) - 1) / 2 for x in range(len(keys))], keys)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Retrieval quality by configuration (labelled relevant pages)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = directory / "retrieval_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path.name)

    if answers:
        names = list(answers)
        keys = ["answer_accuracy", "citation_precision", "abstention_accuracy", "false_abstention_rate"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        width = 0.8 / len(names)
        for index, name in enumerate(names):
            ax.bar([x + index * width for x in range(len(keys))], [answers[name][k] for k in keys], width,
                   label=answers[name]["label"], color=palette[(index * 2) % len(palette)])
        ax.set_xticks([x + width * (len(names) - 1) / 2 for x in range(len(keys))], [k.replace("_", " ") for k in keys])
        ax.set_ylim(0, 1.05)
        ax.set_title("Answer-level metrics (deterministic checks)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = directory / "answer_metrics.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.name)

    name = "table_aware_hybrid" if "table_aware_hybrid" in best_scores else next(iter(best_scores))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for label, values, color, y in (("answerable", best_scores[name]["answerable"], "#2F5D8A", 1),
                                    ("unanswerable", best_scores[name]["unanswerable"], "#B54708", 0)):
        values = [v for v in values if v is not None]
        ax.scatter(values, [y] * len(values), color=color, label=label, alpha=0.8)
    ax.axvline(threshold, color="#1B2A41", linestyle="--", label=f"RAG_MIN_SCORE = {threshold}")
    ax.set_yticks([0, 1], ["unanswerable", "answerable"])
    ax.set_xlabel("best cosine similarity of the retrieved chunks")
    ax.set_title(f"Similarity gate calibration ({name})")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    path = directory / "similarity_gate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path.name)
    return written


def main() -> int:
    # Answers contain Ω, µ, °C...: print them even when the Windows console or a redirected file uses cp1252.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default=",".join(CONFIGS), help="retrieval configurations")
    parser.add_argument("--answer-configs", default=",".join(DEFAULT_ANSWER_CONFIGS))
    parser.add_argument("--ks", default="1,3,5,10")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k for answer generation (default RAG_TOP_K)")
    parser.add_argument("--llm", choices=["ollama", "gemini", "mistral", "none"], default=None,
                        help="LLM provider (default LLM_PROVIDER from .env)")
    parser.add_argument("--judge", choices=["none", "gemini", "ollama"], default="none")
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--allow-unreachable-llm", action="store_true",
                        help="run even if the LLM server does not answer (answers then fall back to extractive quotes)")
    parser.add_argument("--store", default=None, help="evaluation vector store (default data/eval_vector_store)")
    args = parser.parse_args()

    settings = get_settings()
    if args.llm:
        settings = settings.model_copy(update={"llm_provider": args.llm})
    ks = sorted(int(k) for k in args.ks.split(","))
    top_k = args.top_k or settings.rag_top_k
    configs = [c for c in args.configs.split(",") if c]
    answer_configs = [] if args.skip_answers else [c for c in args.answer_configs.split(",") if c]
    unknown = [c for c in configs + answer_configs if c not in CONFIGS]
    if unknown:
        parser.error(f"unknown configuration(s): {unknown}; choose from {list(CONFIGS)}")

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    documents, problems = load_corpus_documents(settings.corpus_dir)
    if problems or not documents:
        print("Corpus problems:\n  " + "\n  ".join(problems or ["no document"]))
        print("Run: python scripts/download_corpus.py")
        return 2
    print(f"Corpus: {len(documents)} documents; dataset: {len(questions)} questions")

    errors = validate_dataset(questions, page_texts(documents))
    if errors:
        print("Dataset labels do not match the corpus:\n  " + "\n  ".join(errors))
        return 3
    print("Dataset verified against the PDF text (key facts on labelled pages, unanswerable terms absent).")

    store_dir = Path(args.store) if args.store else settings.data_dir / "eval_vector_store"
    modes = {CONFIGS[c]["parsing_mode"] for c in configs + answer_configs}
    print("Indexing (evaluation store: %s)" % store_dir)
    pipelines = build_pipelines(settings, documents, modes, store_dir, args.reindex)
    embedder = next(iter(pipelines.values())).embedder

    print("Retrieval metrics")
    retrieval, retrieval_rows, best_scores = evaluate_retrieval(pipelines, questions, ks, configs)

    answers, answer_rows, tests = {}, [], []
    client = build_llm_client(settings) if answer_configs else None
    if client is not None and hasattr(client, "ping") and not client.ping() and not args.allow_unreachable_llm:
        print(f"The LLM {llm_label(client)} is unreachable: every answer would silently fall back to extractive quotes "
              "and the results would not measure generation. Start the server (e.g. `ollama serve`) or pass "
              "--allow-unreachable-llm. Existing results were left unchanged.")
        return 4
    if client is not None and hasattr(client, "warm_up"):
        try:
            print(f"Loading {llm_label(client)} ...")
            print(f"  model ready in {client.warm_up():.1f} s")
        except LLMError as error:
            if not args.allow_unreachable_llm:
                print(f"The LLM could not be loaded: {error}. Existing results were left unchanged.")
                return 4
            print(f"  warm-up failed: {error}")
    label = llm_label(client) if client else "none (extractive answers)"
    strict = client is not None and not args.allow_unreachable_llm
    judge = None
    if args.judge != "none":
        judge = build_llm_client(settings.model_copy(update={"llm_provider": args.judge, "llm_temperature": 0.0}))
    if answer_configs:
        print(f"Answer metrics with {label}")
        try:
            answers, answer_rows = evaluate_answers(pipelines, questions, answer_configs, client, top_k, judge, strict)
            print("Tests T1-T5 (table_aware_hybrid)")
            tests = academic_tests(pipelines["table_aware"], questions, client, top_k, "hybrid", strict)
        except GenerationFailure as failure:
            print(f"Run stopped: {failure}\nNo result was written: the existing results were left unchanged.")
            return 5

    RESULTS.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    common = {
        "generated_at": generated_at, "llm": label,
        "generation": generation_counts(answer_rows + tests),
        "embedding_model": embedder.name,
        "embedding_dimension": embedder.dimension, "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap, "top_k": top_k, "threshold": pipelines[next(iter(pipelines))].min_score,
        "corpus": [{"document": d.filename, "title": d.title, "sha256": d.sha256, "source_url": d.source_url}
                   for d in documents],
    }
    figures = charts(retrieval, answers, best_scores, common["threshold"], ks, RESULTS / "figures")
    experiments = {
        "kind": "rag_experiments",
        "description": "Baseline vs table-aware vs hybrid retrieval and answers",
        **common,
        "dataset": {"file": str(DATASET.relative_to(ROOT)).replace("\\", "/"), "questions": len(questions),
                    "answerable": sum(1 for q in questions if not q.get("unanswerable")),
                    "unanswerable": sum(1 for q in questions if q.get("unanswerable"))},
        "configurations": {c: CONFIGS[c] for c in configs},
        "metric_definitions": {
            "hit@k": "1 if at least one labelled relevant page is in the top k",
            "recall@k": "share of the labelled relevant groups (one per document) covered by the top k",
            "precision@k": "share of the top k chunks that come from a labelled relevant page",
            "mrr": "mean reciprocal rank of the first relevant chunk (depth %d)" % max(ks),
            "answer_accuracy": "answerable questions whose answer contains every expected key fact (deterministic)",
            "citation_precision": "share of citations pointing to a labelled relevant page (answered questions)",
            "abstention_accuracy": "unanswerable questions answered with insufficient_information",
            "false_abstention_rate": "answerable questions wrongly answered with insufficient_information",
            "answers_with_unsupported_numbers": "answered questions containing a number absent from the cited sources "
                                                "(deterministic faithfulness proxy)",
            "judge_*": "LLM-as-judge scores (only with --judge); not deterministic, reported separately",
        },
        "retrieval_metrics": retrieval,
        "answer_metrics": answers,
        "similarity_scores": best_scores,
        "per_question": answer_rows or retrieval_rows,
        "retrieval_per_question": retrieval_rows,
        "figures": figures,
    }
    (RESULTS / "rag_experiments.json").write_text(json.dumps(experiments, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(RESULTS / "retrieval_per_question.csv", retrieval_rows)
    write_csv(RESULTS / "retrieval_metrics.csv", [{"config": k, **v} for k, v in retrieval.items()])
    if answers:
        write_csv(RESULTS / "answers_per_question.csv", answer_rows)
        write_csv(RESULTS / "answer_metrics.csv", [{"config": k, **v} for k, v in answers.items()])
    if tests:
        academic = {"kind": "academic_tests", "description": "Mandatory tests T1-T5", **common,
                    "generation": generation_counts(tests),
                    "parsing_mode": "table_aware", "retrieval_mode": "hybrid", "tests": tests}
        (RESULTS / "academic_tests.json").write_text(json.dumps(academic, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results written to {RESULTS.relative_to(ROOT)} ({', '.join(figures) or 'no chart'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
