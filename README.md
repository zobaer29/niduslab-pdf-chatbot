# NidusLab PDF Chatbot

A Python + FastAPI chatbot built to answer questions strictly from **`Machine_Learning_Essentials.pdf`** (48 pages, 9 chapters + Appendix A), handling plain text, structured tables, drawn figures, and numeric calculations without hallucinating outside facts.

---

## Project Structure

```text
niduslab-pdf-chatbot/
├── data/
│   ├── source/Machine_Learning_Essentials.pdf
│   ├── extracted/
│   │   ├── extracted_text.json
│   │   ├── extracted_tables.json
│   │   ├── extracted_figures.json
│   │   └── chunks.json
│   ├── figures/
│   └── vector_store/
├── app/
│   ├── main.py                     # Implemented
│   ├── api/routes.py               # Implemented
│   ├── models/schemas.py           # Implemented
│   ├── static/index.html           # Implemented (Bonus Web UI)
│   └── services/
│       ├── pdf_extractor.py        # Implemented
│       ├── table_extractor.py      # Implemented
│       ├── figure_analyzer.py      # Implemented
│       ├── chunker.py              # Implemented
│       ├── embeddings.py           # Implemented
│       ├── retriever.py            # Implemented
│       ├── calculator.py           # Implemented
│       └── answer_generator.py     # Implemented
├── scripts/inspect_pdf.py          # Implemented
├── tests/                          # Implemented (unit, API & 25-question eval)
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── ARCHITECTURE.md
├── TEST_REPORT.md                  # Implemented
└── AI_USAGE.md
```

---

## Setup & How to Run

### 1. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` in the project root (do not commit `.env` to Git):
```bash
cp .env.example .env
```
Then set `GEMINI_API_KEY` inside `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the implemented extraction pipeline
Extract page text (`48` pages -> `data/extracted/extracted_text.json`):
```bash
python app/services/pdf_extractor.py
```

Extract all `15` numbered tables (`data/extracted/extracted_tables.json`):
```bash
python app/services/table_extractor.py
```

Crop all `18` figures and generate/cache vision descriptions (`data/figures/` & `data/extracted/extracted_figures.json`):
```bash
python app/services/figure_analyzer.py
```

Build content-aware chunks (`218` chunks -> `data/extracted/chunks.json`):
```bash
python app/services/chunker.py
```

Build FAISS vector index (`data/vector_store/`):
```bash
python app/services/embeddings.py
```

Test retrieval on sample queries:
```bash
python app/services/retriever.py
```

Test grounded answer generation + Python calculations:
```bash
python app/services/answer_generator.py
```

### 4. Run the FastAPI server & Web UI
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/` for the interactive Web UI (chat history, response latency, and side-by-side matched table/figure preview), or `http://127.0.0.1:8000/docs` for Swagger UI.

### 5. Run with Docker (optional)
```bash
docker build -t niduslab-pdf-chatbot .
docker run --rm -p 8000:8000 --env-file .env niduslab-pdf-chatbot
# or: docker compose up --build
```

### 6. Run tests & 25-question evaluation
```bash
pytest -v
python tests/run_evaluation.py
```

Expected endpoint contract:
- `POST /ask`
  - Request: `{"question": "Which algorithms are slow to scale to big data?"}`
  - Response:
    ```json
    {
      "answer": "...",
      "sources": [
        {
          "section": "A.1 Algorithm Selection Guide",
          "page": 47,
          "type": "table",
          "label": "Table A.1.1"
        }
      ]
    }
    ```

---

## Key Design Choices

### 1. Text Extraction (`app/services/pdf_extractor.py`)
- Uses **PyMuPDF (`fitz`)** to extract clean text page-by-page (`page` `1` to `48`) into `data/extracted/extracted_text.json`.

### 2. Tables (`app/services/table_extractor.py`)
- The book uses horizontal-rule (booktabs-style) tables rather than full grid boxes, while `ChapterSummary` and `WorkedExample` callouts are drawn inside single-column rectangular borders.
- **Why PyMuPDF `find_tables()` instead of default `pdfplumber`**: Default `pdfplumber.extract_tables()` missed the real booktabs tables and extracted the 19 bordered callout boxes instead.
- `table_extractor.py` now uses `pymupdf` `find_tables()` paired with:
  - Bounding-box proximity matching against `Table X.Y.Z.` captions (filtering out TOC pages and callout boxes).
  - Font/line-clustered section detection so headings like `6.1 k-Nearest Neighbours` and `A.1 Algorithm Selection Guide` are captured accurately.
  - Horizontal-rule header splitting, empty split-column merging (`Table A.1.1`), 2D matrix row expansion (`Table 5.3.1`), and wrapped continuation-row + hyphenation cleanup.
- Each table retains its structured `headers` and `rows` instead of being flattened into a single line.

### 3. Figures (`app/services/figure_analyzer.py`)
- The PDF contains 18 vector-drawn figures (plots, a decision tree, neural network diagrams) rather than standalone embedded image files.
- `figure_analyzer.py` locates all 18 `Figure X.Y.Z.` captions, clusters vector drawings above each caption to crop tight PNGs into `data/figures/`, detects the enclosing section via font/line clustering, and generates detailed searchable descriptions via Gemini Vision (`gemini-3.5-flash-lite` with fallback models and incremental caching in `data/extracted/figure_descriptions_cache.json`).
- Descriptions are saved in `data/extracted/extracted_figures.json` so downstream retrieval can run without live vision calls at query time.

### 4. Chunking & Vector Search (`app/services/chunker.py`, `embeddings.py`, `retriever.py`)
- **Content-aware chunking (`chunker.py`)**: Uses PyMuPDF layout bounding boxes to exclude TOC pages, running headers/footers, and already-extracted table/figure regions, while keeping every `Definition`, `Worked Example`, `Key Idea`, `Chapter Summary`, and numbered formula (`(2.2.1)`, `(2.3.1)`, `(3.1.1)`, `(4.1.1)`) atomic (`max_chars=800`, sentence-boundary overlap `120` for long prose). Produces `218` chunks (`181` text, `4` formula, `15` table, `18` figure).
- **Embeddings & FAISS (`embeddings.py`)**: Computes L2-normalized `3072`-dimensional vectors via `google-genai` (`gemini-embedding-001` with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types and Free Tier `429` retry handling) and stores a `faiss.IndexFlatIP` index plus `index_config.json` in `data/vector_store/`.
- **Hybrid retrieval (`retriever.py`)**: Scores all `218` chunks combining FAISS cosine similarity with stopword-filtered lexical overlap and exact table/figure label boosts.

### 5. Maths & Grounding (`app/services/calculator.py`, `app/services/answer_generator.py`)
- **Python math evaluator (`calculator.py`)**: Detects book-grounded numeric questions and executes exact arithmetic in Python (house-price linear model, Bayes' theorem medical test, confusion matrix / fraud precision-recall-F1, sigmoid, softmax, gradient descent step, logistic odds multiplier, and AST-based `safe_eval_math`), returning step-by-step working.
- **Grounded answer generation (`answer_generator.py`)**: Retrieves top matching chunks via `ChunkRetriever`, injects any verified Python calculation, and calls Gemini (`gemini-3.5-flash-lite` with fallback models) with strict JSON output (`found`, `answer`, `used_chunk_ids`). Out-of-book queries return `"I don't know..."` with `sources: []`, and false-premise questions are corrected from the book.

---

## What Does Not Work Well Yet (Current Status)

- **Implemented & verified**:
  - `pdf_extractor.py` -> extracts all 48 pages cleanly (`data/extracted/extracted_text.json`).
  - `table_extractor.py` -> extracts all 15 numbered tables (`Table 1.2.1` to `Table A.1.1`) cleanly (`data/extracted/extracted_tables.json`).
  - `figure_analyzer.py` -> crops all 18 figures (`data/figures/`) and saves cached Gemini Vision descriptions (`data/extracted/extracted_figures.json`).
  - `chunker.py` -> produces `218` layout-aware chunks preserving tables, figures, callouts, and formulas (`data/extracted/chunks.json`).
  - `embeddings.py` & `retriever.py` -> builds the `3072`-dim `gemini-embedding-001` FAISS index (`data/vector_store/`) and retrieves the right sources across text, table, figure, and formula queries.
  - `calculator.py` & `answer_generator.py` -> executes book formulas in Python and generates grounded answers with citations (or `"I don't know"` + `sources: []` when out of scope).
  - `main.py`, `routes.py`, `schemas.py` -> exposes `GET /` (Web UI), `GET /health`, and `POST /ask` via FastAPI with Pydantic validation (`422`) and structured error handling (`503`/`502`).
  - `app/static/index.html` -> bonus Web UI with `localStorage` chat history, latency tracking, and side-by-side table/figure rendering.
  - `scripts/inspect_pdf.py` -> inspects source PDF pages, tables, figures, formulas, and extracted artifacts.
  - `tests/` & `TEST_REPORT.md` -> `4/4` `pytest` unit/API checks passing and `25/25` (`100%`) post-fix evaluation across text, tables, figures, calculations, and out-of-book queries (`21/25` on initial run before fixing 3 documented issues).
  - `Dockerfile`, `.dockerignore`, `docker-compose.yml` -> containerized deployment verified live on port `8000`.
- **Known limitations**:
  - Live query answering depends on external Gemini API availability (`503` spikes can increase latency due to fallback retries).
  - `calculator.py` handles the textbook's explicit formulas and models; arbitrary open-ended word problems not matching a book formula fall back to LLM reasoning over retrieved chunks.
