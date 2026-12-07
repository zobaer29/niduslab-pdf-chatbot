# AI Usage Disclosure

This document honestly describes how I built `niduslab-pdf-chatbot`, what I wrote and handled myself, and where AI tools assisted.

---

## 1. Which AI tools were used, and what they were used for

- **ChatGPT & Gemini (Research & Planning)**:
  - Used during initial research to compare PDF extraction approaches (`PyMuPDF` vs `pdfplumber`), explore chunking strategies for textbooks with tables and figures, evaluate vector store options (`FAISS`), and plan the FastAPI `/ask` architecture.
- **Antigravity (Coding Assistance, Debugging & Documentation)**:
  - Used inside the editor as a coding assistant for scaffolding boilerplate, refactoring edge cases during debugging, implementing modules from my pipeline design, Docker setup, and drafting markdown documentation.

---

## 2. Which parts I wrote or handled myself, and which parts the AI mostly wrote

- **Written, Configured & Reviewed by Me**:
  - Designed the overall folder architecture and module split (`pdf_extractor`, `table_extractor`, `figure_analyzer`, `chunker`, `embeddings`, `retriever`, `calculator`, `answer_generator`, FastAPI API).
  - Set up the Python virtual environment (`venv/`), installed and tested dependencies, configured `.env` (`GEMINI_API_KEY`) and `.gitignore`, placed `Machine_Learning_Essentials.pdf` in `data/source/`, and managed the GitHub repository, commits, and rebase/merge resolution (`origin/main`).
  - Implemented `app/services/pdf_extractor.py` (including switching from console preview to structured JSON export in `data/extracted/extracted_text.json`).
  - Wrote the initial implementations of `table_extractor.py`, `figure_analyzer.py`, `chunker.py`, `embeddings.py`, and `retriever.py`, ran them locally, and verified intermediate JSON artifacts (`extracted_text.json`, `extracted_tables.json`, `extracted_figures.json`, `chunks.json`, `index_config.json`) against the PDF.
  - Audited the codebase, caught runtime/import bugs (such as the missing `sentence_transformers` import in `embeddings.py`, table extraction mismatches, and doc status drift), and requested Docker containerization.
- **Mostly Written / Refactored with AI Assistance (Antigravity)**:
  - Scaffolded initial directory/file placeholders and Docker configuration (`Dockerfile`, `.dockerignore`, `docker-compose.yml`).
  - Refactored edge-case logic in `table_extractor.py` (PyMuPDF `find_tables()` + bounding-box caption/section matching), `figure_analyzer.py` (cropped figure PNGs + Gemini Vision fallback/caching), `chunker.py` (PDF layout/callout box boundaries), and `embeddings.py` / `retriever.py` (Free Tier `429` retry handling + full-corpus hybrid scoring).
  - Implemented and refactored `table_extractor.py`, `figure_analyzer.py`, `chunker.py`, `embeddings.py`, `retriever.py`, `calculator.py`, `answer_generator.py`, FastAPI layer (`schemas.py`, `routes.py`, `main.py`), `app/static/index.html` (bonus Web UI), `scripts/inspect_pdf.py`, and test suite (`tests/`), and drafted `README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md`, `requirements.txt`, `.env.example`, and `AI_USAGE.md` under my review.

---

## 3. One AI idea I did not accept, and why

- **What was rejected**: Relying solely on `pdfplumber`'s default table detection or letting embeddings default to an uninstalled local `sentence-transformers` model / flattening tables and boxes straight into plain text chunks without inspecting intermediate JSON files.
- **Why**: Flattening tables destroys row/column alignment (e.g., Ridge vs. Lasso in `Table 3.5.1` or `Table A.1.1`), and adding `sentence-transformers` + PyTorch would bloat the environment unnecessarily when Gemini embeddings + FAISS work cleanly. Inspecting each stage's JSON output (`extracted_text.json`, `extracted_tables.json`, `extracted_figures.json`, `chunks.json`) before moving to the next stage let me catch structural errors early.

---

## 4. Mistakes the AI made, and how I found them

1. **Table extraction capturing callout boxes instead of real tables**:
   - The initial `pdfplumber`-based `table_extractor.py` extracted 19 entries that were all single-column `ChapterSummary` and `WorkedExample` boxes, missed 9 real tables, and mismatched captions onto wrong boxes.
   - **How I found it**: Opened and checked `data/extracted/extracted_tables.json` directly against `Machine_Learning_Essentials.pdf`.
   - **Fix**: Switched to PyMuPDF `find_tables()` with bounding-box caption matching, font-clustered section headings, horizontal-rule header splitting, and wrapped-row merging.
2. **Broken `sentence_transformers` import and model/batch bugs in embeddings & figures**:
   - `embeddings.py` referenced `from sentence_transformers import SentenceTransformer` even though `sentence-transformers` is not installed in `venv/`, and `gemini-embedding-2` collapsed 50-item batches into a single vector (`(5, 3072)` instead of `(218, 3072)`).
   - **How I found it**: Checked `embeddings.py` import errors in the editor and inspected retrieval results / `index_config.json`.
   - **Fix**: Removed the unused `sentence_transformers` branch, switched to `gemini-embedding-001` with batch-length assertions and Free Tier `429` retry-delay handling, and verified all `218` chunks in `data/vector_store/`.
