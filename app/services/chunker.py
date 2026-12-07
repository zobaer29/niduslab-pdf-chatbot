import json
import re
from pathlib import Path
from typing import Any

import pymupdf

try:
    from app.services.figure_analyzer import (
        _compute_figure_crop_rect,
        _find_figure_captions,
    )
    from app.services.table_extractor import (
        _extract_sections_on_page,
        _find_table_captions,
        _join_text_fragments,
        _match_caption_to_table,
    )
except ImportError:
    from figure_analyzer import (  # type: ignore[no-redef]
        _compute_figure_crop_rect,
        _find_figure_captions,
    )
    from table_extractor import (  # type: ignore[no-redef]
        _extract_sections_on_page,
        _find_table_captions,
        _join_text_fragments,
        _match_caption_to_table,
    )


_FORMULA_NUM_RE = re.compile(r"\(\d+\.\d+\.\d+\)")
_CALLOUT_PREFIXES = (
    "Definition ",
    "Worked Example:",
    "Key Idea",
    "Chapter Summary",
)


def _clean_pdf_block_text(raw_text: str) -> str:
    """Normalize line breaks inside a PDF block while repairing wrapped hyphenated words."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in (raw_text or "").splitlines()]
    result = ""
    for line in lines:
        if not line:
            continue
        result = _join_text_fragments(result, line)
    return re.sub(r"\s+", " ", result).strip()


def _detect_section_from_text(text: str, fallback_section: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if "?" in line or len(line) > 75:
            continue
        match = re.match(r"^(\d+\.\d+|A\.\d+)\s+([A-Z][A-Za-z0-9\s\-–—/(),]+)$", line)
        if match:
            title = re.sub(r"\s+", " ", match.group(2)).strip()
            return f"{match.group(1)} {title}"
    return fallback_section


def _extract_chapter_heading(page: pymupdf.Page) -> str | None:
    """Detect chapter title on chapter opener pages (e.g., 'Chapter 1: What Is Machine Learning?')."""
    chap_num = ""
    chap_title_parts: list[str] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            max_size = max(s.get("size", 0.0) for s in spans)
            txt = re.sub(r"\s+", " ", "".join(s.get("text", "") for s in spans)).strip()
            if not txt:
                continue
            if max_size >= 45.0 and re.match(r"^(\d+|A)$", txt):
                chap_num = txt
            elif 20.0 <= max_size <= 30.0:
                chap_title_parts.append(txt)
    if chap_num and chap_title_parts:
        return f"Chapter {chap_num}: {' '.join(chap_title_parts)}"
    if chap_title_parts and chap_title_parts[0] == "Preface":
        return "Preface"
    return None


def _is_toc_page(page_text: str) -> bool:
    first_lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()][:3]
    is_contents = any(ln == "Contents" or ln.endswith("CONTENTS") for ln in first_lines)
    dot_leaders = len(re.findall(r"(?:\.\s*){5,}", page_text))
    return is_contents and dot_leaders >= 5


def _get_page_exclusion_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Return bounding rects for tables and figures already extracted separately."""
    excluded: list[pymupdf.Rect] = []

    table_captions = _find_table_captions(page)
    if table_captions:
        used_caps: set[int] = set()
        for tbl in sorted(page.find_tables().tables, key=lambda t: t.bbox[1]):
            cap = _match_caption_to_table(tbl.bbox, table_captions, used_caps)
            if cap is not None:
                tb = pymupdf.Rect(tbl.bbox)
                excluded.append(pymupdf.Rect(tb.x0 - 5, cap["y0"] - 4, tb.x1 + 5, tb.y1 + 5))

    fig_captions = _find_figure_captions(page)
    prev_y1: float | None = None
    for cap in fig_captions:
        rect = _compute_figure_crop_rect(page, cap["y0"], cap["y1"], prev_y1)
        # Include figure top labels (e.g., 'Input Hidden 1 Hidden 2 Output' on page 39)
        excluded.append(pymupdf.Rect(rect.x0, max(42.0, rect.y0 - 15.0), rect.x1, rect.y1))
        prev_y1 = cap["y1"]

    return excluded


def _get_callout_boxes(
    page: pymupdf.Page,
    excluded_rects: list[pymupdf.Rect],
) -> list[pymupdf.Rect]:
    """Find outer rectangular boxes enclosing Definition, Worked Example, Key Idea, and Chapter Summary."""
    raw_boxes: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        if rect.width <= 250.0 or rect.height <= 30.0 or rect.y0 <= 35.0:
            continue
        if any(_rect_overlap_ratio(rect, ex) > 0.4 for ex in excluded_rects):
            continue
        raw_boxes.append(pymupdf.Rect(rect))

    # Keep outer box when nested/duplicate borders exist (e.g., Worked Example title bar + body box)
    raw_boxes.sort(key=lambda r: (r.y0, -r.height))
    outer_boxes: list[pymupdf.Rect] = []
    for rect in raw_boxes:
        if any(
            rect.y0 >= existing.y0 - 3.0 and rect.y1 <= existing.y1 + 3.0
            for existing in outer_boxes
        ):
            continue
        preview = re.sub(r"\s+", " ", page.get_text("text", clip=rect)).strip()
        if preview.startswith(_CALLOUT_PREFIXES):
            outer_boxes.append(rect)
    return outer_boxes


def _rect_overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty or a.get_area() <= 0:
        return 0.0
    return inter.get_area() / a.get_area()


def _sentence_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) >= 2 and len(sentences[-1]) <= overlap_chars + 40:
        return sentences[-1]
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:].lstrip()
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx < len(snippet) - 10:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def _chunk_prose_group(
    paragraphs: list[str],
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Pack prose paragraphs up to max_chars without splitting short/medium paragraphs."""
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            buf = ""
            for sent in sentences:
                if len(sent) > max_chars:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    step = max(1, max_chars - overlap_chars)
                    for start in range(0, len(sent), step):
                        part = sent[start : start + max_chars].strip()
                        if part:
                            chunks.append(part)
                    continue
                cand = f"{buf} {sent}".strip() if buf else sent
                if len(cand) <= max_chars:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    tail = _sentence_overlap(buf, overlap_chars)
                    cand_with_tail = f"{tail} {sent}".strip() if tail else sent
                    buf = cand_with_tail if len(cand_with_tail) <= max_chars else sent
            if buf:
                chunks.append(buf)
            continue

        candidate = f"{current} {para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)
    return chunks


def _extract_pdf_layout_units(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract clean ordered prose, callout, and formula units from the PDF using layout bounding boxes."""
    doc = pymupdf.open(pdf_path)
    units: list[dict[str, Any]] = []
    current_section = "Preface / Overview"

    try:
        for page_num, page in enumerate(doc, start=1):
            raw_page_text = page.get_text("text")
            if page_num == 1 or _is_toc_page(raw_page_text):
                continue

            chap_heading = _extract_chapter_heading(page)
            if chap_heading:
                current_section = chap_heading

            page_sections = _extract_sections_on_page(page)
            excluded_rects = _get_page_exclusion_rects(page)
            callout_boxes = _get_callout_boxes(page, excluded_rects)

            # Collect text items (both standalone blocks and atomic callout boxes) sorted top-to-bottom
            items: list[dict[str, Any]] = []
            for box in callout_boxes:
                box_text = _clean_pdf_block_text(page.get_text("text", clip=box))
                if box_text:
                    items.append(
                        {
                            "y0": float(box.y0),
                            "text": box_text,
                            "atomic": True,
                            "type": "formula" if _FORMULA_NUM_RE.search(box_text) else "text",
                        }
                    )

            for block in page.get_text("blocks"):
                x0, y0, x1, y1, raw_text, *_ = block
                rect = pymupdf.Rect(x0, y0, x1, y1)
                # Skip running headers and bottom page numbers
                if y1 < 42.0 or y0 > 680.0:
                    continue
                # Skip table, figure, and already-captured callout box regions
                if any(_rect_overlap_ratio(rect, ex) > 0.35 for ex in excluded_rects):
                    continue
                if any(_rect_overlap_ratio(rect, bx) > 0.35 for bx in callout_boxes):
                    continue

                cleaned = _clean_pdf_block_text(raw_text)
                if not cleaned:
                    continue
                # Skip standalone giant chapter number or chapter title already tracked in section
                if re.match(r"^(\d+|A)$", cleaned):
                    continue
                if chap_heading and y0 < 165.0:
                    chap_body = chap_heading.split(":", 1)[-1].strip()
                    parts = chap_heading.split()
                    alt_title = f"{parts[1].rstrip(':')} {chap_body}" if len(parts) > 1 else chap_heading
                    if cleaned in chap_heading or cleaned == alt_title:
                        continue
                # Skip section heading lines themselves (tracked via page_sections)
                if any(
                    abs(y0 - sec_y0) <= 5.0 and cleaned in sec_title
                    for sec_y0, sec_title in page_sections
                ):
                    continue

                items.append(
                    {
                        "y0": float(y0),
                        "text": cleaned,
                        "atomic": False,
                        "type": "formula" if _FORMULA_NUM_RE.search(cleaned) else "text",
                    }
                )

            items.sort(key=lambda it: it["y0"])

            # Attach inline numbered formulas (e.g., (3.1.1), (4.1.1)) to their introducing paragraph
            merged_items: list[dict[str, Any]] = []
            for it in items:
                if (
                    it["type"] == "formula"
                    and not it["atomic"]
                    and merged_items
                    and not merged_items[-1]["atomic"]
                ):
                    prev = merged_items[-1]
                    prev["text"] = f"{prev['text']} {it['text']}".strip()
                    prev["type"] = "formula"
                    prev["atomic"] = True
                else:
                    merged_items.append(it)

            # Assign exact section at each item's vertical position
            for it in merged_items:
                item_section = current_section
                for sec_y0, sec_title in page_sections:
                    if sec_y0 < it["y0"]:
                        item_section = sec_title
                    else:
                        break
                units.append(
                    {
                        "page": page_num,
                        "section": item_section,
                        "text": it["text"],
                        "atomic": it["atomic"],
                        "type": it["type"],
                    }
                )

            if page_sections:
                current_section = page_sections[-1][1]
    finally:
        doc.close()

    return units


def _fallback_units_from_text_json(pages_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback unit extraction when the source PDF is unavailable."""
    units: list[dict[str, Any]] = []
    current_section = "Preface / Overview"
    for page_entry in pages_data:
        page_num = int(page_entry.get("page", 0))
        page_text = str(page_entry.get("text", ""))
        if page_num == 1 or _is_toc_page(page_text):
            continue
        current_section = _detect_section_from_text(page_text, current_section)
        for para in re.split(r"\n\s*\n", page_text):
            cleaned = _clean_pdf_block_text(para)
            if not cleaned:
                continue
            is_atomic = cleaned.startswith(_CALLOUT_PREFIXES) or bool(
                _FORMULA_NUM_RE.search(cleaned)
            )
            units.append(
                {
                    "page": page_num,
                    "section": current_section,
                    "text": cleaned,
                    "atomic": is_atomic,
                    "type": "formula" if _FORMULA_NUM_RE.search(cleaned) else "text",
                }
            )
    return units


def _format_table_chunk(table_item: dict[str, Any]) -> str:
    headers = table_item.get("headers") or []
    rows = table_item.get("rows") or []
    caption = table_item.get("caption") or table_item.get("table_number") or ""
    section = table_item.get("section") or ""
    page = table_item.get("page")

    lines = [
        f"Section: {section} | Page: {page}",
        f"Caption: {caption}",
    ]
    if headers:
        lines.append("Columns: " + " | ".join(str(h) for h in headers))
    for idx, row in enumerate(rows, start=1):
        row_pairs = []
        for col_i, cell in enumerate(row):
            col_name = headers[col_i] if col_i < len(headers) else f"Col {col_i + 1}"
            prefix = f"{col_name}: " if col_name else ""
            row_pairs.append(f"{prefix}{cell}")
        lines.append(f"Row {idx}: " + "; ".join(row_pairs))
    return "\n".join(lines).strip()


def _format_figure_chunk(fig_item: dict[str, Any]) -> str:
    caption = fig_item.get("caption") or fig_item.get("figure_number") or ""
    section = fig_item.get("section") or ""
    page = fig_item.get("page")
    desc = fig_item.get("description") or ""

    lines = [
        f"Section: {section} | Page: {page}",
        f"Caption: {caption}",
    ]
    if desc:
        lines.append(f"Figure Details: {desc}")
    return "\n".join(lines).strip()


def build_chunks(
    text_path: str | Path = "data/extracted/extracted_text.json",
    tables_path: str | Path = "data/extracted/extracted_tables.json",
    figures_path: str | Path = "data/extracted/extracted_figures.json",
    output_path: str | Path = "data/extracted/chunks.json",
    max_chars: int = 800,
    overlap_chars: int = 120,
    pdf_path: str | Path = "data/source/Machine_Learning_Essentials.pdf",
) -> list[dict[str, Any]]:
    t_path = Path(text_path)
    tb_path = Path(tables_path)
    fg_path = Path(figures_path)
    out_path = Path(output_path)
    pdf_file = Path(pdf_path)

    if pdf_file.exists():
        units = _extract_pdf_layout_units(pdf_file)
    elif t_path.exists():
        pages_data = json.loads(t_path.read_text(encoding="utf-8"))
        units = _fallback_units_from_text_json(pages_data)
    else:
        raise FileNotFoundError(
            f"Neither PDF ({pdf_file}) nor extracted text ({t_path}) was found."
        )

    tables_data = json.loads(tb_path.read_text(encoding="utf-8")) if tb_path.exists() else []
    figures_data = json.loads(fg_path.read_text(encoding="utf-8")) if fg_path.exists() else []

    chunks: list[dict[str, Any]] = []
    chunk_id = 0

    def add_chunk(text: str, section: str, page: int, ctype: str, label: str = "") -> None:
        nonlocal chunk_id
        cleaned = text.strip()
        if not cleaned:
            return
        chunk_id += 1
        chunks.append(
            {
                "chunk_id": f"chk_{chunk_id:04d}",
                "text": cleaned,
                "section": section,
                "page": page,
                "type": ctype,
                "label": label,
            }
        )

    # Group contiguous non-atomic prose units on the same (page, section), keeping atomics intact
    prose_buffer: list[str] = []
    prose_page = 0
    prose_section = ""

    def flush_prose() -> None:
        nonlocal prose_buffer, prose_page, prose_section
        if not prose_buffer:
            return
        for part in _chunk_prose_group(prose_buffer, max_chars=max_chars, overlap_chars=overlap_chars):
            add_chunk(part, prose_section, prose_page, "text", "")
        prose_buffer = []

    for unit in units:
        if unit["atomic"]:
            flush_prose()
            add_chunk(unit["text"], unit["section"], unit["page"], unit["type"], "")
        else:
            if prose_buffer and (
                unit["page"] != prose_page or unit["section"] != prose_section
            ):
                flush_prose()
            prose_page = unit["page"]
            prose_section = unit["section"]
            prose_buffer.append(unit["text"])

    flush_prose()

    for tbl in tables_data:
        label = str(tbl.get("table_number") or "").strip()
        add_chunk(
            _format_table_chunk(tbl),
            str(tbl.get("section") or "Unknown Section"),
            int(tbl.get("page") or 0),
            "table",
            label,
        )

    for fig in figures_data:
        label = str(fig.get("figure_number") or "").strip()
        add_chunk(
            _format_figure_chunk(fig),
            str(fig.get("section") or "Unknown Section"),
            int(fig.get("page") or 0),
            "figure",
            label,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return chunks


if __name__ == "__main__":
    created = build_chunks()
    type_counts: dict[str, int] = {}
    for c in created:
        type_counts[c["type"]] = type_counts.get(c["type"], 0) + 1
    print(f"Created {len(created)} chunks in data/extracted/chunks.json")
    print("Breakdown by type:", type_counts)
