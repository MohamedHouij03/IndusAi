"""IndusAI retrieval-augmented generation pipeline.

One module per stage of the pipeline:

1. loading.py        - load corpus/uploaded PDFs with their metadata
2. parsing.py        - page-level text and table extraction (PyMuPDF)
3. preprocessing.py  - cleaning of industrial documents (headers/footers, broken lines, units)
4. chunking.py       - page-bounded chunks with metadata
5. embeddings.py     - Sentence Transformers embedding model
6. vector_store.py   - persistent ChromaDB index
7. retrieval.py      - semantic / keyword (BM25) / hybrid Top-k retrieval
8. prompting.py      - context augmentation with grounding and prompt-injection defences
9. generation.py     - grounded answer generation, citation checks, insufficient information
   pipeline.py       - orchestration of the stages
"""
