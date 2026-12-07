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
│   │   └── extracted_tables.json
│   └── figures/
├── app/
│   ├── main.py
│   ├── api/routes.py
│   ├── models/schemas.py
│   └── services/
│       ├── pdf_extractor.py        # Implemented
│       ├── table_extractor.py      # Implemented
│       ├── figure_analyzer.py      # Planned
│       ├── chunker.py              # Planned
│       ├── embeddings.py           # Planned
│       ├── retriever.py            # Planned
│       ├── calculator.py           # Planned
│       └── answer_generator.py     # Planned
├── scripts/inspect_pdf.py
├── tests/
├── requirements.txt
├── ARCHITECTURE.md
├── TEST_REPORT.md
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
Create a `.env` file in the project root (do not commit `.env` to Git):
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

### 4. Run the FastAPI server (once API & RAG modules are completed)
```bash
uvicorn app.main:app --reload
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

### 3. Figures (Planned — `app/services/figure_analyzer.py`)
- The PDF contains vector-drawn figures (plots, decision tree, neural network diagrams) rather than standalone embedded image files.
- Planned design: render figure regions to `data/figures/` and generate searchable text descriptions using Gemini vision, stored alongside figure number, caption, section, and page so the API can run from saved descriptions without needing live vision calls at query time.

### 4. Chunking & Vector Search (Planned — `chunker.py`, `embeddings.py`, `retriever.py`)
- Planned design: structure-aware chunking that keeps every table, formula, and worked example intact (never splitting a table or worked example across chunks), embedded with `google-genai` and indexed in **FAISS** (`faiss-cpu`).

### 5. Maths & Grounding (Planned — `calculator.py`, `answer_generator.py`)
- Planned design: compute numeric formulas (such as house price predictions, Bayes' theorem, precision/recall/F1) in **Python** inside `calculator.py` rather than trusting LLM arithmetic, and return `"I don't know"` with `sources: []` whenever the book does not contain the answer.

---

## What Does Not Work Well Yet (Current Status)

- **Implemented & verified**:
  - `pdf_extractor.py` -> extracts all 48 pages cleanly (`data/extracted/extracted_text.json`).
  - `table_extractor.py` -> extracts all 15 numbered tables (`Table 1.2.1` to `Table A.1.1`) cleanly (`data/extracted/extracted_tables.json`).
- **Not yet implemented**:
  - Figure extraction/descriptions (`figure_analyzer.py`), chunking (`chunker.py`), FAISS embedding/retrieval (`embeddings.py`, `retriever.py`), Python math evaluator (`calculator.py`), LLM answer generation (`answer_generator.py`), FastAPI endpoints (`main.py`, `routes.py`, `schemas.py`), and evaluation suite (`tests/`, `TEST_REPORT.md`).
  - `.env.example` still needs to be added before pushing the final submission.
