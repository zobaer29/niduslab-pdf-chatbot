# NidusLab PDF Chatbot

A Python and FastAPI chatbot that answers questions only from `Machine_Learning_Essentials.pdf` (48 pages, 9 chapters plus Appendix A). It handles plain text, structured tables, drawn figures and numeric calculations, and it does not answer from outside facts.

## Project structure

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

## Setup and how to run

### 1. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` in the project root and keep `.env` out of Git:
```bash
cp .env.example .env
```
Then set `GEMINI_API_KEY` inside `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the extraction pipeline
Extract page text. This reads `48` pages and writes `data/extracted/extracted_text.json`:
```bash
python app/services/pdf_extractor.py
```

Extract all `15` numbered tables to `data/extracted/extracted_tables.json`:
```bash
python app/services/table_extractor.py
```

Crop all `18` figures and generate cached vision descriptions (`data/figures/` and `data/extracted/extracted_figures.json`):
```bash
python app/services/figure_analyzer.py
```

Build the content-aware chunks. This produces `218` chunks in `data/extracted/chunks.json`:
```bash
python app/services/chunker.py
```

Build the FAISS vector index in `data/vector_store/`:
```bash
python app/services/embeddings.py
```

Test retrieval on sample queries:
```bash
python app/services/retriever.py
```

Test grounded answer generation and the Python calculations:
```bash
python app/services/answer_generator.py
```

### 4. Run the FastAPI server and web UI
```bash
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/` for the web UI, which shows chat history, response latency and a side-by-side preview of the matched table or figure. Swagger UI is at `http://127.0.0.1:8000/docs`.

### 5. Run with Docker (optional)
```bash
docker build -t niduslab-pdf-chatbot .
docker run --rm -p 8000:8000 --env-file .env niduslab-pdf-chatbot
# or: docker compose up --build
```

### 6. Run the tests and the 25-question evaluation
```bash
pytest -v
python tests/run_evaluation.py
```

### Endpoint contract

`POST /ask` takes `{"question": "Which algorithms are slow to scale to big data?"}` and returns:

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

## Design choices

### 1. Text extraction (`app/services/pdf_extractor.py`)
PyMuPDF (`fitz`) extracts clean text page by page (`page` `1` to `48`) into `data/extracted/extracted_text.json`.

### 2. Tables (`app/services/table_extractor.py`)
The book uses horizontal-rule (booktabs-style) tables rather than full grid boxes, while `ChapterSummary` and `WorkedExample` callouts sit inside single-column rectangular borders. Default `pdfplumber.extract_tables()` missed the real booktabs tables and extracted the 19 bordered callout boxes instead, so `table_extractor.py` uses PyMuPDF `find_tables()` with these additions:

- Bounding-box proximity matching against `Table X.Y.Z.` captions, which filters out TOC pages and callout boxes.
- Font and line clustering for section detection, so headings like `6.1 k-Nearest Neighbours` and `A.1 Algorithm Selection Guide` are captured accurately.
- Horizontal-rule header splitting, merging of empty split columns (`Table A.1.1`), 2D matrix row expansion (`Table 5.3.1`), and cleanup of wrapped continuation rows and hyphenation.

Each table keeps its structured `headers` and `rows` instead of being flattened into one line.

### 3. Figures (`app/services/figure_analyzer.py`)
The PDF has 18 vector-drawn figures (plots, a decision tree, neural network diagrams) and no standalone embedded images. `figure_analyzer.py` locates all 18 `Figure X.Y.Z.` captions, clusters the vector drawings above each caption to crop tight PNGs into `data/figures/`, and detects the enclosing section by font and line clustering. It then generates detailed searchable descriptions with Gemini Vision (`gemini-3.5-flash-lite`, with fallback models and incremental caching in `data/extracted/figure_descriptions_cache.json`). The descriptions are saved in `data/extracted/extracted_figures.json`, so retrieval needs no live vision calls at query time.

### 4. Chunking and vector search (`chunker.py`, `embeddings.py`, `retriever.py`)
`chunker.py` uses PyMuPDF layout bounding boxes to exclude TOC pages, running headers and footers, and regions already extracted as tables or figures. Every `Definition`, `Worked Example`, `Key Idea`, `Chapter Summary` and numbered formula (`(2.2.1)`, `(2.3.1)`, `(3.1.1)`, `(4.1.1)`) stays in one piece. Long prose is split at `max_chars=800` with a sentence-boundary overlap of `120`. The result is `218` chunks: `181` text, `4` formula, `15` table and `18` figure.

`embeddings.py` computes L2-normalized `3072`-dimensional vectors through `google-genai`, using `gemini-embedding-001` with the `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types and retry handling for Free Tier `429` errors. It stores a `faiss.IndexFlatIP` index and `index_config.json` in `data/vector_store/`.

`retriever.py` scores all `218` chunks by combining FAISS cosine similarity, stopword-filtered lexical overlap and exact table/figure label boosts.

### 5. Maths and grounding (`calculator.py`, `answer_generator.py`)
`calculator.py` detects numeric questions that the book covers and runs the arithmetic in Python: the house-price linear model, the Bayes' theorem medical test, confusion matrix and fraud precision/recall/F1, sigmoid, softmax, a gradient descent step, the logistic odds multiplier, and an AST-based `safe_eval_math`. It returns step-by-step working.

`answer_generator.py` retrieves the top matching chunks through `ChunkRetriever`, injects any verified Python calculation, and calls Gemini (`gemini-3.5-flash-lite`, with fallback models) with strict JSON output (`found`, `answer`, `used_chunk_ids`). Out-of-book queries return `"I don't know..."` with `sources: []`, and false-premise questions are corrected from the book.

## Current status and limitations

Implemented and verified:

- `pdf_extractor.py` extracts all 48 pages cleanly (`data/extracted/extracted_text.json`).
- `table_extractor.py` extracts all 15 numbered tables, `Table 1.2.1` to `Table A.1.1` (`data/extracted/extracted_tables.json`).
- `figure_analyzer.py` crops all 18 figures (`data/figures/`) and saves cached Gemini Vision descriptions (`data/extracted/extracted_figures.json`).
- `chunker.py` produces `218` layout-aware chunks that preserve tables, figures, callouts and formulas (`data/extracted/chunks.json`).
- `embeddings.py` and `retriever.py` build the `3072`-dim `gemini-embedding-001` FAISS index (`data/vector_store/`) and retrieve the right sources for text, table, figure and formula queries.
- `calculator.py` and `answer_generator.py` run book formulas in Python and generate grounded answers with citations, or `"I don't know"` with `sources: []` when the question is out of scope.
- `main.py`, `routes.py` and `schemas.py` expose `GET /` (web UI), `GET /health` and `POST /ask` through FastAPI, with Pydantic validation (`422`) and structured error handling (`503`/`502`).
- `app/static/index.html` is a bonus web UI with `localStorage` chat history, latency tracking and side-by-side table/figure rendering.
- `scripts/inspect_pdf.py` inspects the source PDF pages, tables, figures, formulas and extracted artifacts.
- `tests/` and `TEST_REPORT.md`: `4/4` `pytest` unit/API checks pass, and the evaluation scores `25/25` (`100%`) across text, tables, figures, calculations and out-of-book queries. It scored `21/25` on the initial run, before three documented issues were fixed.
- `Dockerfile`, `.dockerignore` and `docker-compose.yml` give a containerized deployment, verified live on port `8000`.

Known limitations:

- Live answers depend on the Gemini API. During `503` spikes, fallback retries can increase latency.
- `calculator.py` handles the textbook's explicit formulas and models. Open-ended word problems that match no book formula fall back to LLM reasoning over the retrieved chunks.
