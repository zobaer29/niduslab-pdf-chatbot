# AI Usage Disclosure

This document honestly describes how AI tools were used during the development of `niduslab-pdf-chatbot`.

---

## 1. Which AI tools were used, and what they were used for

- **ChatGPT & Gemini (Research & Planning)**:
  - Used for researching RAG architecture patterns for textbook PDFs, comparing PDF extraction libraries (`PyMuPDF` vs `pdfplumber`), designing chunking strategies that preserve tables/worked examples, evaluating vector stores (`FAISS`), and planning the FastAPI `/ask` API layout.
- **Antigravity (Coding, Debugging & Documentation)**:
  - Used in the workspace to scaffold the project folder/file layout, implement/fix and test `table_extractor.py`, `figure_analyzer.py`, `chunker.py`, `embeddings.py`, `retriever.py`, `calculator.py`, and `answer_generator.py`, and maintain `.env.example`, `ARCHITECTURE.md`, `README.md`, `requirements.txt`, and `AI_USAGE.md`.

---

## 2. Which parts the AI mostly wrote, and which parts I wrote or changed myself

- **Written / Set Up by Me**:
  - Set up the local Python virtual environment (`venv/`), configured `.env` (`GEMINI_API_KEY`) and `.gitignore`, placed `Machine_Learning_Essentials.pdf` in `data/source/`, and managed Git commits (`origin/main`).
  - Wrote the initial `app/services/pdf_extractor.py` script (and replaced its console preview with JSON export to `data/extracted/extracted_text.json`).
  - Wrote the first draft of `app/services/table_extractor.py` using `pdfplumber` and generated the initial `extracted_tables.json` for review.
- **Mostly Written / Updated by AI (Antigravity)**:
  - Created the initial project directory/file structure from the planned layout.
  - Implemented and refactored `table_extractor.py`, `figure_analyzer.py`, `chunker.py`, `embeddings.py`, `retriever.py`, `calculator.py`, and `answer_generator.py` (layout-aware extraction/chunking, Gemini Vision descriptions, FAISS hybrid retrieval, deterministic Python math, and grounded generation).
  - Drafted `.env.example`, `requirements.txt`, `ARCHITECTURE.md`, `README.md`, and `AI_USAGE.md`.

---

## 3. One AI idea I did not accept, and why

- **What was rejected**: Relying solely on `pdfplumber`'s default table detection or flattening tables/callout boxes straight into plain text chunks without inspecting the intermediate JSON outputs per page.
- **Why**: Flattening tables loses row/column alignment (for example, comparing Ridge vs. Lasso in `Table 3.5.1` or reading `Table A.1.1`), and blind extraction without checking `data/extracted/` hides structural errors early in the pipeline. Keeping explicit, inspectable JSON files (`extracted_text.json`, `extracted_tables.json`) before building the chunker and retriever made it possible to catch and fix extraction mistakes immediately.

---

## 4. One mistake the AI made, and how I found it

- **The mistake**:
  1. The initial `pdfplumber`-based `table_extractor.py` produced 19 entries in `data/extracted/extracted_tables.json` where **zero** entries were real tables—all 19 were single-column bordered `ChapterSummary` and `WorkedExample` boxes, 9 real tables were completely missing, and captions from real tables (`Table 4.4.1`, `5.3.2`, `5.5.1`, `6.1.1`, `6.2.1`, `8.2.1`, `9.3.1`) were mismatched onto callout boxes with adjacent paragraphs swallowed into `caption`.
  2. Even after switching to PyMuPDF `find_tables()`, the first pass mislabeled `Table 6.1.1`'s section as `5.5 Diagnosing Problems` (because `6.1` and italic `k-Nearest Neighbours` sat on slightly different `y` coordinates) and left wrapped column-0 word fragments (`"ples"`, `"tion"`, `"gression"`, `"bours"`) as separate rows.
- **How it was found**:
  - By directly opening and inspecting `data/extracted/extracted_tables.json` alongside `Machine_Learning_Essentials.pdf`, cross-checking all 15 numbered tables page-by-page.
- **How it was fixed**:
  - Updated `app/services/table_extractor.py` to cluster heading spans by vertical position (`y0`), split headers via horizontal rules, collapse split empty columns, expand `Table 5.3.1` stacked rows, and merge wrapped continuation rows with hyphenation cleanup—verified by re-running and inspecting all 15 extracted tables in `extracted_tables.json`.
