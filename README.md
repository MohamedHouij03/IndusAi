# IndusAI

IndusAI is a retrieval-augmented generation (RAG) application for technical PDF documentation. It answers questions
from a document corpus, cites the document and page of every answer, and says so when the documents do not contain
the information. The included corpus is three power-MOSFET datasheets.

## Features

- **Question answering** with document and page citations, session history (follow-up questions) and a diagnostic
  mode that shows the retrieved chunks, their scores, the timings and the prompt.
- **Insufficient-information handling**: a similarity threshold before generation, then an explicit
  `insufficient_information` status from the model.
- **Document library**: PDF upload, duplicate detection, automatic classification, re-indexing, raw and
  preprocessed text, detected tables.
- **Structured extraction** of specifications (value, unit, min/typ/max, conditions, page), checked against the page
  text and reviewed before approval.
- **Comparison** of documented values across documents and requirement checks (e.g. `RDS(on) <= 30 mΩ`).
- **Evaluation** page and script: retrieval and answer metrics, tests T1–T5, retrieval and chunk inspection, health and configuration.

## Technologies

| Component | Choice | Reason |
|---|---|---|
| Interface | Streamlit | Python-only UI, quick to build multi-page tools |
| API | FastAPI, Pydantic | Typed endpoints and validated request/response schemas |
| Parsing | PyMuPDF | Fast text extraction with page numbers and table detection (`find_tables`) |
| Chunking | Custom page-bounded chunker | Chunks never cross a page, so each citation points to one page |
| Embeddings | Sentence Transformers `intfloat/multilingual-e5-small` | Small (384 dimensions), runs on CPU, French and English |
| Vector store | ChromaDB (persistent, cosine) | Local, no server, metadata filters |
| Keyword search | BM25 + Reciprocal Rank Fusion | Exact matching of part numbers and symbols (`STP40NF10`, `RDS(on)`) |
| LLM | Ollama `llama3.1:8b` (Gemini and Mistral configurable) | Local, free, structured JSON output |
| Storage | SQLAlchemy + SQLite | Document and extraction records without a database server |

## Architecture

```
Streamlit (frontend/) --REST--> FastAPI (backend/api) --> RAG pipeline (backend/rag) --> ChromaDB, Ollama
                                                      --> services (backend/services) --> SQLite, PDF storage
```

RAG pipeline, one module per stage in `backend/rag/`:

| Stage | File | Role |
|---|---|---|
| 1. Loading | `loading.py` | Read corpus or uploaded PDFs with their metadata |
| 2. Parsing | `parsing.py` | Page text and tables with PyMuPDF; table rows serialized with their headers (`serialize_table_row`) |
| 3. Preprocessing | `preprocessing.py` | Remove repeated headers/footers, normalize units and Unicode |
| 4. Chunking and metadata | `chunking.py` | 1000-character chunks, 150 overlap, page-bounded; metadata: document, file, page, section, source URL |
| 5. Embeddings | `embeddings.py` | `multilingual-e5-small` |
| 6. Indexing and storage | `vector_store.py` | Persistent ChromaDB collection |
| 7. Retrieval | `retrieval.py` | Top-k semantic, BM25 or hybrid (default); when a question names several documents, each keeps a share of the Top-k |
| 8. Context augmentation | `prompting.py` | Prompt with numbered sources `[S1]…`, conversation history and grounding rules |
| 9. Generation | `generation.py` | JSON answer from the LLM, citation validation, unsupported-number check, insufficient information |

`pipeline.py` runs the stages. Each answer records how it was produced (`generation`): `llm`, `retrieval_gate`,
`extractive` (no LLM configured) or `extractive_fallback` (LLM call failed, shown in the interface).

```
backend/      api/, rag/, services/, models/, schemas/, database/
frontend/     app.py, pages/, components/, styles/, static/
corpus/       manifest.json (sources, checksums); pdfs/ is downloaded
evaluation/   datasets/rag_questions.json, results/ (JSON, CSV, figures/)
scripts/      download_corpus.py, evaluate_rag.py, bootstrap_env.py
```

## Corpus

Three STMicroelectronics N-channel power MOSFET datasheets in English, 38 pages in total, with a text layer.

| Document | Pages | Source |
|---|---|---|
| STP16NF06 / STP16NF06FP | 14 | https://www.st.com/resource/en/datasheet/stp16nf06.pdf |
| STP60NF06 | 12 | https://www.st.com/resource/en/datasheet/stp60nf06.pdf |
| STP40NF10 | 12 | https://www.st.com/resource/en/datasheet/stp40nf10.pdf |

The PDFs are copyrighted by STMicroelectronics and are not stored in this repository.
`python scripts/download_corpus.py` downloads them from these URLs and checks their SHA-256 checksums
(`corpus/manifest.json`).

## Installation

Requirements: Python 3.12+, [Ollama](https://ollama.com), about 1 GB of disk space for the embedding model.

```bash
git clone <repository-url> indusai && cd indusai
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/bootstrap_env.py      # creates .env with a random API_KEY
python scripts/download_corpus.py    # downloads and verifies the 3 datasheets
ollama pull llama3.1:8b
```

Defaults are in `backend/config.py`; any of them can be overridden in `.env`. Main variables: `LLM_PROVIDER` (`ollama`,
`gemini`, `mistral`, `none`), `OLLAMA_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE` / `CHUNK_OVERLAP`, `RAG_TOP_K`,
`RAG_MIN_SCORE`, `RETRIEVAL_MODE`.

## Running

With Ollama running (Ollama app or `ollama serve`) and the virtual environment activated:

```bash
python -m uvicorn backend.main:app --port 8000   # API; indexes the corpus on first start
python -m streamlit run frontend/app.py          # interface: http://localhost:8501
```

```bash
python scripts/evaluate_rag.py         # evaluation (about 8 min, Ollama required)
```

API documentation: http://localhost:8000/docs (every `/api` endpoint requires the `X-API-Key` header).

## Evaluation

`scripts/evaluate_rag.py` uses 27 labelled questions (`evaluation/datasets/rag_questions.json`): 23 answerable and
4 whose answer is not in the corpus. Results in `evaluation/results/` were measured on 2026-12-19 with
`llama3.1:8b` (temperature 0), Top-k 5 and a similarity threshold of 0.80. All 86 answers were generated by the LLM.

**Retrieval (23 answerable questions)**

| Configuration | Hit@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Plain text + semantic (baseline) | 0.435 | 0.891 | 0.935 | 0.667 |
| Plain text + hybrid | 0.565 | 0.978 | 0.978 | 0.754 |
| Table-aware + semantic | 0.565 | 0.848 | 0.957 | 0.736 |
| Table-aware + BM25 | 0.652 | 0.783 | 0.957 | 0.750 |
| **Table-aware + hybrid (default)** | 0.565 | **0.978** | **1.000** | 0.739 |

**Answers**

| Configuration | Answer accuracy (23) | Abstention on absent information (4) | Citation precision | Answers with unsupported numbers |
|---|---|---|---|---|
| Plain text + semantic (baseline) | 0.087 | 1.000 | 0.950 | 0.500 |
| Table-aware + semantic | 0.957 | 1.000 | 0.913 | 0.043 |
| **Table-aware + hybrid (default)** | **1.000** | **1.000** | 0.935 | 0.087 |

Mean answer time: about 5.5 s (RTX 5050 laptop GPU).

**Tests T1–T5** (default configuration, `evaluation/results/academic_tests.json`)

| Test | Question | Answer | Source |
|---|---|---|---|
| T1 explicit | Maximum drain-source voltage of the STP40NF10? | 100 V | stp40nf10.pdf p.3 |
| T2 explicit | Maximum static drain-source on-resistance of the STP60NF06 and test conditions? | 0.016 Ω at VGS = 10 V, ID = 30 A | stp60nf06.pdf p.4 |
| T3 multi-passage | Continuous drain current at TC = 25 °C of the STP16NF06 and of the STP60NF06? | 16 A and 60 A | stp16nf06.pdf p.3, stp60nf06.pdf p.3 |
| T4 reformulation | How much power can the 100 V transistor dissipate when its case is held at 25 degrees? | 150 W | stp40nf10.pdf p.3 |
| T5 absent information | MTBF of the STP60NF06? | Insufficient information | none |

Observations:
- Table-aware parsing has the largest effect: with plain text, tables lose their structure and the model picks
  wrong rows or columns (T2: 0.014 Ω typical instead of 0.016 Ω max; T4: 62.5 W instead of 150 W).
- Hybrid retrieval improves Recall@3 from 0.848 to 0.978.
- Unanswerable questions are rejected by the model, not by the threshold: their similarity scores (0.845–0.869)
  overlap those of answerable questions (0.835–0.904).

Limitations: small corpus (3 datasheets, 27 questions written for this project); the key-fact metric does not
penalize extra wrong values (E09 adds an incorrect "62 nC max"); T3 omits the 11 A TO-220FP variant; the
multi-document retrieval rule was tuned on the comparison question E19 of this same question set.
