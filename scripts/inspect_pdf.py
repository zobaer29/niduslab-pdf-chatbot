import argparse
import json
import re
from pathlib import Path
from typing import Any

import pymupdf


PDF_PATH = Path("data/source/Machine_Learning_Essentials.pdf")
EXTRACTED_DIR = Path("data/extracted")
VECTOR_STORE_DIR = Path("data/vector_store")


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_source_pdf(pdf_path: Path) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    table_pages: list[tuple[int, str]] = []
    figure_pages: list[tuple[int, str]] = []
    formula_pages: list[tuple[int, str]] = []

    try:
        total_pages = len(doc)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            for m in re.finditer(r"(?m)^(Table\s+[A-Z0-9]+(?:\.\d+)*)\.", text):
                table_pages.append((page_num, m.group(1)))
            for m in re.finditer(r"(?m)^(Figure\s+(?:\d+\.\d+\.\d+|A\.\d+\.\d+))\.", text):
                figure_pages.append((page_num, m.group(1)))
            for m in re.finditer(r"\((\d+\.\d+\.\d+)\)", text):
                formula_pages.append((page_num, m.group(0)))
    finally:
        doc.close()

    print(f"=== Source PDF: {pdf_path} ===")
    print(f"Total pages: {total_pages}")
    print(f"Tables detected ({len(table_pages)}): " + ", ".join(f"{lbl} (p.{p})" for p, lbl in table_pages))
    print(f"Figures detected ({len(figure_pages)}): " + ", ".join(f"{lbl} (p.{p})" for p, lbl in figure_pages))
    print(f"Numbered formulas ({len(formula_pages)}): " + ", ".join(f"{eq} (p.{p})" for p, eq in formula_pages))


def inspect_extracted_artifacts() -> None:
    print("\n=== Extracted Artifacts Audit ===")

    text_data = _load_json(EXTRACTED_DIR / "extracted_text.json")
    if isinstance(text_data, list):
        empty_pages = [x.get("page") for x in text_data if not str(x.get("text", "")).strip()]
        print(f"extracted_text.json: {len(text_data)} pages (empty={empty_pages})")
    else:
        print("extracted_text.json: missing")

    tables_data = _load_json(EXTRACTED_DIR / "extracted_tables.json")
    if isinstance(tables_data, list):
        print(f"extracted_tables.json: {len(tables_data)} tables")
    else:
        print("extracted_tables.json: missing")

    figures_data = _load_json(EXTRACTED_DIR / "extracted_figures.json")
    if isinstance(figures_data, list):
        with_desc = sum(1 for x in figures_data if str(x.get("description", "")).strip())
        missing_png = [
            x.get("figure_number")
            for x in figures_data
            if not Path(str(x.get("image_path", ""))).exists()
        ]
        print(
            f"extracted_figures.json: {len(figures_data)} figures "
            f"(with_desc={with_desc}, missing_png={missing_png})"
        )
    else:
        print("extracted_figures.json: missing")

    chunks_data = _load_json(EXTRACTED_DIR / "chunks.json")
    if isinstance(chunks_data, list):
        counts: dict[str, int] = {}
        for c in chunks_data:
            ctype = str(c.get("type", "unknown"))
            counts[ctype] = counts.get(ctype, 0) + 1
        print(f"chunks.json: {len(chunks_data)} chunks {counts}")
    else:
        print("chunks.json: missing")

    idx_cfg = _load_json(VECTOR_STORE_DIR / "index_config.json")
    if isinstance(idx_cfg, dict):
        print(f"vector_store/index_config.json: {idx_cfg}")
    else:
        print("vector_store/index_config.json: missing")


def inspect_single_page(pdf_path: Path, page_num: int) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    try:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of range (1..{len(doc)})")
        raw_text = doc[page_num - 1].get_text("text").strip()
    finally:
        doc.close()

    print(f"=== Page {page_num} Inspection ===")
    preview = raw_text[:600] + ("..." if len(raw_text) > 600 else "")
    print(f"--- PDF Text Preview ({len(raw_text)} chars) ---\n{preview}")

    tables_data = _load_json(EXTRACTED_DIR / "extracted_tables.json") or []
    page_tables = [t for t in tables_data if t.get("page") == page_num]
    if page_tables:
        print(f"\n--- Extracted Tables on Page {page_num} ---")
        for t in page_tables:
            print(f"{t.get('table_number')} | {t.get('section')} | headers={t.get('headers')}")
            for row in t.get("rows", []):
                print(f"  {row}")

    figures_data = _load_json(EXTRACTED_DIR / "extracted_figures.json") or []
    page_figs = [f for f in figures_data if f.get("page") == page_num]
    if page_figs:
        print(f"\n--- Extracted Figures on Page {page_num} ---")
        for f in page_figs:
            desc_preview = str(f.get("description", ""))[:220].replace("\n", " ")
            print(f"{f.get('figure_number')} | {f.get('section')} | {f.get('image_path')}")
            print(f"  Caption: {f.get('caption')}")
            print(f"  Desc: {desc_preview}...")

    chunks_data = _load_json(EXTRACTED_DIR / "chunks.json") or []
    page_chunks = [c for c in chunks_data if c.get("page") == page_num]
    if page_chunks:
        print(f"\n--- Chunks on Page {page_num} ({len(page_chunks)}) ---")
        for c in page_chunks:
            txt_preview = str(c.get("text", ""))[:120].replace("\n", " ")
            print(
                f"  {c.get('chunk_id')} | {c.get('type'):7s} | "
                f"{c.get('label') or '-':12s} | {c.get('section')} | {txt_preview}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Machine_Learning_Essentials.pdf and extracted pipeline artifacts."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=PDF_PATH,
        help="Path to source PDF file.",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Inspect extracted text, tables, figures, and chunks for a specific page (1-48).",
    )
    args = parser.parse_args()

    if args.page is not None:
        inspect_single_page(args.pdf, args.page)
    else:
        inspect_source_pdf(args.pdf)
        inspect_extracted_artifacts()


if __name__ == "__main__":
    main()
