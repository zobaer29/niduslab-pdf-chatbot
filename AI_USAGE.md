# AI Usage Disclosure

This file explains how I used AI tools while building the NidusLab PDF chatbot for `Machine_Learning_Essentials.pdf`, what I handled myself, and what I caught or changed along the way.

## 1. Which AI Tools I Used and Why
- **ChatGPT & Gemini:** Used for early planning and comparing ideas, such as `PyMuPDF` vs `pdfplumber`, keeping tables and figures intact during chunking, choosing FAISS for vector search, and structuring the FastAPI `/ask` flow.
- **Antigravity (in-editor):** Used while coding, debugging, and writing docs to scaffold files, refine edge cases, help set up Docker files, and draft initial markdown notes.

## 2. What I Did Myself vs. What AI Mostly Wrote
- **Handled or wrote myself:**
  - Planned the overall folder layout and module split (`pdf_extractor`, `table_extractor`, `figure_analyzer`, `chunker`, `embeddings`, `retriever`, `calculator`, `answer_generator`, FastAPI routes/schemas/app).
  - Set up `venv/`, installed packages, managed `.env` and `.gitignore`, placed the source PDF in `data/source/`, and handled Git commits, branches/merges, and pushing to GitHub.
  - Built and updated `app/services/pdf_extractor.py` to export structured JSON (`data/extracted/extracted_text.json`) instead of only printing a console preview.
  - Ran the extraction, chunking, and indexing steps locally and checked the generated JSON files (`extracted_text.json`, `extracted_tables.json`, `extracted_figures.json`, `chunks.json`, `index_config.json`) against the actual PDF.
  - Audited the project and caught runtime/import bugs, table mismatches, and out-of-sync documentation, plus asked for the Docker setup.
- **Mostly written or refactored with AI help:**
  - Initial file scaffolds and Docker configuration (`Dockerfile`, `.dockerignore`, `docker-compose.yml`).
  - Edge-case fixes in `table_extractor.py`, `figure_analyzer.py`, `chunker.py`, `embeddings.py`, and `retriever.py` (caption/section matching, figure PNG cropping and vision descriptions, callout box boundaries, 429 retry handling, and hybrid scoring).
  - Implementations of `calculator.py`, `answer_generator.py`, FastAPI files (`schemas.py`, `routes.py`, `main.py`), `app/static/index.html`, `scripts/inspect_pdf.py`, and `tests/`.
  - First drafts of `README.md`, `ARCHITECTURE.md`, `TEST_REPORT.md`, `requirements.txt`, `.env.example`, and this `AI_USAGE.md`, which I reviewed and adjusted.

## 3. An AI Idea I Did Not Accept (and Why)
- **Flattening tables into plain text chunks:** Early on, a quick text-only chunking approach would have flattened tables and callout boxes into plain lines of text. I did not accept that because a table loses its row-and-column meaning once flattened, for example when comparing methods like Ridge vs. Lasso in Table 3.5.1 or checking scalability in Table A.1.1. Instead, I kept tables structured and checked each stage's JSON output before moving forward.

## 4. A Mistake AI Made and How I Found It
- **Table extraction grabbing callout boxes and broken embedding batch/import behavior:**
  - The initial `pdfplumber`-based table extractor pulled 19 entries that were all single-column `ChapterSummary` and `WorkedExample` boxes instead of the real textbook tables, with mismatched captions. I caught this by opening `data/extracted/extracted_tables.json` and comparing it directly against `Machine_Learning_Essentials.pdf`.
  - Also, `embeddings.py` had an import for `sentence_transformers` that wasn't installed in `venv/`, and using `gemini-embedding-2` collapsed batch inputs into fewer vectors than expected. I caught those from the import error and by checking the index shape and retrieval results.
  - To fix them, I moved table extraction to PyMuPDF `find_tables()` with caption/section/row handling, and updated `embeddings.py` to use `gemini-embedding-001` with batch checks and retry/rate-limit handling, then verified all 218 chunks in `data/vector_store/`.