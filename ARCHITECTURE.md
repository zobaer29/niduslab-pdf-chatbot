# Architecture — NidusLab PDF Chatbot

This document describes how `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + Appendix A) is processed into structured, searchable knowledge chunks and how a user question on `POST /ask` produces a grounded answer.

## 1. End-to-End Pipeline

```text
+-------------------------------------------------------------------+
|                   OFFLINE INGESTION PIPELINE                      |
+-------------------------------------------------------------------+
|  data/source/Machine_Learning_Essentials.pdf (48 pages)           |
|       |                                                           |
|       +---> [pdf_extractor.py]     ---> data/extracted/           |
|       |      (PyMuPDF text)              extracted_text.json      |
|       |                                                           |
|       +---> [table_extractor.py]   ---> data/extracted/           |
|       |      (PyMuPDF find_tables)       extracted_tables.json    |
|       |      (15 structured tables)                               |
|       |                                                           |
|       +---> [figure_analyzer.py]   ---> data/figures/ +           |
|              (render + vision desc)      figure descriptions      |
|                      |                                            |
|                      v                                            |
|              [chunker.py]                                         |
|              (preserves tables, formulas, worked examples intact; |
|               attaches metadata: section, page, type, label)      |
|                      |                                            |
|                      v                                            |
|              [embeddings.py] ---> FAISS Index + Chunk Metadata    |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
|                     ONLINE QUERY PIPELINE                         |
+-------------------------------------------------------------------+
|  Client: POST /ask {"question": "..."}                            |
|       |                                                           |
|       v                                                           |
|  [routes.py] + [schemas.py] (validate non-empty input)            |
|       |                                                           |
|       v                                                           |
|  [retriever.py] (embed question -> FAISS top-k chunk search)      |
|       |                                                           |
|       +---> (if calculation needed) ---> [calculator.py]          |
|       |                                   (exact arithmetic in    |
|       |                                    Python, not in LLM)    |
|       v                                                           |
|  [answer_generator.py] (Gemini LLM grounded strictly in chunks)   |
|       |                                                           |
|       +---> Book has answer:                                      |
|       |       {"answer": "...", "sources": [{section, page,       |
|       |         type, label}]}                                    |
|       +---> Not in book:                                          |
|               {"answer": "I don't know ...", "sources": []}       |
+-------------------------------------------------------------------+
```

## 2. Module Responsibilities & Current Implementation Status

| Layer | Module | Role | Status |
| :--- | :--- | :--- | :--- |
| Extraction | `app/services/pdf_extractor.py` | Extracts page-by-page text from the PDF into `data/extracted/extracted_text.json`. | Implemented |
| Extraction | `app/services/table_extractor.py` | Extracts all 15 numbered tables with `caption`, `section`, `page`, `headers`, and `rows` into `data/extracted/extracted_tables.json`. | Implemented |
| Extraction | `app/services/figure_analyzer.py` | Extracts/crops the 18 vector figures (`data/figures/`) and generates cached vision descriptions linked to figure number, caption, section, and page in `data/extracted/extracted_figures.json`. | Implemented |
| Indexing | `app/services/chunker.py` | Splits PDF content into `218` layout-aware chunks without breaking tables, figures, formulas, or worked examples, attaching citation metadata (`data/extracted/chunks.json`). | Implemented |
| Indexing | `app/services/embeddings.py` | Generates `3072`-d vector embeddings (`gemini-embedding-001`) and stores a FAISS (`IndexFlatIP`) index in `data/vector_store/`. | Implemented |
| Query | `app/services/retriever.py` | Embeds incoming questions and retrieves top matching chunks using FAISS cosine similarity + lexical/label hybrid scoring. | Implemented |
| Query | `app/services/calculator.py` | Performs deterministic Python calculations for numeric/formula questions (house-price model, Bayes, confusion matrix/fraud metrics, sigmoid, softmax, gradient descent, odds multiplier, safe AST math). | Implemented |
| Query | `app/services/answer_generator.py` | Generates grounded answers from retrieved chunks + Python math output with exact citations, or returns `"I don't know"` with empty `sources`. | Implemented |
| API & UI | `app/models/schemas.py`, `app/api/routes.py`, `app/main.py`, `app/static/index.html` | FastAPI app exposing `GET /` (Web UI with chat history, speed tracking, and matched table/figure panel), `GET /health`, and `POST /ask` with Pydantic validation and error handling. | Implemented |
| Deployment | `Dockerfile`, `.dockerignore`, `docker-compose.yml` | Containerized runtime packaging `app/` and `data/` on `python:3.14-slim` (`uvicorn` on port `8000`). | Implemented |
| Tooling & Tests | `scripts/inspect_pdf.py`, `tests/`, `TEST_REPORT.md` | PDF/artifact inspection CLI, unit/API `pytest` suite (`4/4`), and 25-question evaluation suite (`25/25` post-fix). | Implemented |

## 3. Data & Citation Model

Every indexed chunk carries structured metadata so answers can cite the exact source required by `POST /ask`:

- `section`: Section heading (e.g., `"7.1 Decision Trees"`, `"A.1 Algorithm Selection Guide"`)
- `page`: PDF page number (`1` to `48`)
- `type`: One of `"text"`, `"table"`, `"figure"`, `"formula"`
- `label`: Table or figure identifier (e.g., `"Table A.1.1"`, `"Figure 7.1.1"`), or `""` for text/formula chunks
