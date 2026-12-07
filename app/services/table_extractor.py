import json
import re
from pathlib import Path
from typing import Any

import pymupdf


_COMPOUND_HYPHEN_PREFIXES = (
    "high-",
    "eigen-",
    "well-",
    "long-",
    "short-",
    "low-",
    "real-",
    "first-",
    "full-",
    "open-",
    "zero-",
    "self-",
    "non-",
)


def _clean_cell_text(cell: Any) -> str:
    if cell is None:
        return ""
    return re.sub(r"[ \t]+", " ", str(cell)).strip()


def _join_text_fragments(prev: str, curr: str) -> str:
    prev = prev.strip()
    curr = curr.strip()
    if not prev:
        return curr
    if not curr:
        return prev
    if prev.endswith("–") or prev.endswith("—"):
        return f"{prev}{curr}"
    if prev.endswith("-"):
        last_token = prev.split()[-1].lower()
        if last_token in _COMPOUND_HYPHEN_PREFIXES:
            return f"{prev}{curr}"
        return f"{prev[:-1]}{curr}"
    return f"{prev} {curr}"


def _extract_sections_on_page(page: pymupdf.Page) -> list[tuple[float, str]]:
    """Extract numbered section headings (e.g., '1.3 Types of Learning', 'A.1 Algorithm Selection Guide')."""
    heading_lines: list[tuple[float, float, str]] = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            max_size = max(span.get("size", 0.0) for span in spans)
            is_bold = any("Bold" in span.get("font", "") for span in spans)
            if not (is_bold and 13.0 <= max_size <= 16.0):
                continue
            text = "".join(span.get("text", "") for span in spans).strip()
            if text:
                heading_lines.append((float(line["bbox"][1]), float(line["bbox"][0]), text))

    # Merge spans that share the same visual line (e.g. '6.1' + italic 'k' + '-Nearest Neighbours')
    heading_lines.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, str]]] = []
    for item in heading_lines:
        if clusters and abs(item[0] - clusters[-1][0][0]) <= 3.0:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    merged_lines: list[tuple[float, str]] = []
    for cluster in clusters:
        cluster.sort(key=lambda item: item[1])
        y0 = min(item[0] for item in cluster)
        merged_lines.append((y0, " ".join(item[2] for item in cluster)))

    sections: list[tuple[float, str]] = []
    for y0, line_text in merged_lines:
        normalized = re.sub(r"\s+", " ", line_text).strip()
        if re.match(r"^(\d+\.\d+|A\.\d+)\s+.+", normalized):
            sections.append((y0, normalized))
    return sections


def _find_table_captions(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Find 'Table X.Y.Z. ...' caption blocks with their bounding boxes."""
    captions: list[dict[str, Any]] = []
    pattern = re.compile(r"^(Table\s+[A-Z0-9]+(?:\.\d+)*)\.\s*(.+)$", re.DOTALL)
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, raw_text, *_ = block
        text = re.sub(r"\s+", " ", raw_text or "").strip()
        match = pattern.match(text)
        if match:
            label = match.group(1).strip()
            body = match.group(2).strip()
            captions.append(
                {
                    "label": label,
                    "caption": f"{label}. {body}",
                    "y0": float(y0),
                    "y1": float(y1),
                }
            )
    captions.sort(key=lambda item: item["y0"])
    return captions


def _match_caption_to_table(
    table_bbox: tuple[float, float, float, float],
    captions: list[dict[str, Any]],
    used_indices: set[int],
) -> dict[str, Any] | None:
    """Match a detected table to the closest unused caption directly above it."""
    ty0 = table_bbox[1]
    best_idx: int | None = None
    best_distance = float("inf")
    for idx, cap in enumerate(captions):
        if idx in used_indices:
            continue
        if cap["y0"] <= ty0:
            distance = ty0 - cap["y1"]
            if -5.0 <= distance <= 60.0 and distance < best_distance:
                best_distance = distance
                best_idx = idx
    if best_idx is not None:
        used_indices.add(best_idx)
        return captions[best_idx]
    return None


def _find_header_split_y(
    page: pymupdf.Page,
    table_bbox: tuple[float, float, float, float],
) -> float | None:
    """Find the horizontal rule separating the table header from body rows."""
    tx0, ty0, tx1, ty1 = table_bbox
    inner_rules: list[float] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        if (
            rect.x0 >= tx0 - 5.0
            and rect.x1 <= tx1 + 5.0
            and rect.height < 3.0
            and rect.width > 10.0
            and ty0 + 5.0 < rect.y0 < ty1 - 5.0
        ):
            inner_rules.append(float(rect.y0))
    if not inner_rules:
        return None
    return min(inner_rules)


def _normalize_table_rows(
    page: pymupdf.Page,
    table: Any,
) -> tuple[list[str], list[list[str]]]:
    """Split header/body using horizontal rules, collapse empty split cols, and merge wrapped rows."""
    raw_rows = table.extract() or []
    if not raw_rows:
        return [], []

    header_split_y = _find_header_split_y(page, table.bbox)
    header_row_count = 0
    if header_split_y is not None and len(table.rows) == len(raw_rows):
        for row_obj in table.rows:
            mid_y = (row_obj.bbox[1] + row_obj.bbox[3]) / 2.0
            if mid_y < header_split_y:
                header_row_count += 1
    if header_row_count <= 0:
        header_row_count = 1

    raw_headers = raw_rows[:header_row_count]
    raw_body = raw_rows[header_row_count:]
    if not raw_body:
        return [], []

    col_count = max(len(r) for r in raw_rows)

    def _pad(row: list[Any]) -> list[Any]:
        return list(row) + [""] * (col_count - len(row))

    padded_headers = [_pad(r) for r in raw_headers]
    padded_body = [[_clean_cell_text(c) for c in _pad(r)] for r in raw_body]

    # Propagate spanned header labels (where PyMuPDF emits None for merged cells)
    for r in padded_headers:
        last_non_empty = ""
        for c_idx, val in enumerate(r):
            if val is None:
                r[c_idx] = last_non_empty
            else:
                cleaned = _clean_cell_text(val)
                r[c_idx] = cleaned
                if cleaned:
                    last_non_empty = cleaned

    # Merge columns whose body cells are completely empty (e.g., split multi-word headers)
    keep_cols = list(range(col_count))
    c_idx = 1
    while c_idx < len(keep_cols):
        col = keep_cols[c_idx]
        if all(row[col] == "" for row in padded_body):
            prev_col = keep_cols[c_idx - 1]
            for h_row in padded_headers:
                h_row[prev_col] = _join_text_fragments(h_row[prev_col], h_row[col])
            keep_cols.pop(c_idx)
        else:
            c_idx += 1

    # Build unified single-row headers
    headers: list[str] = []
    for col in keep_cols:
        merged_header = ""
        for h_row in padded_headers:
            merged_header = _join_text_fragments(merged_header, h_row[col])
        headers.append(merged_header)

    # Filter body rows to kept columns and expand newline-stacked rows (e.g., confusion matrix)
    expanded_body: list[list[str]] = []
    for row in padded_body:
        filtered = [row[col] for col in keep_cols]
        if not any(filtered):
            continue
        split_cells = [[line.strip() for line in cell.split("\n") if line.strip()] for cell in filtered]
        max_lines = max((len(parts) for parts in split_cells), default=1)
        multi_line_cols = sum(1 for parts in split_cells if len(parts) == max_lines)
        if max_lines > 1 and multi_line_cols >= 2:
            for line_idx in range(max_lines):
                new_row: list[str] = []
                for parts in split_cells:
                    if len(parts) == max_lines:
                        new_row.append(parts[line_idx])
                    elif len(parts) == 1:
                        new_row.append(parts[0])
                    else:
                        new_row.append("")
                expanded_body.append(new_row)
        else:
            expanded_body.append([re.sub(r"\s+", " ", cell).strip() for cell in filtered])

    # Merge wrapped continuation lines (empty col 0, hyphenated wrap in col 0, or empty cols 1..N)
    merged_rows: list[list[str]] = []
    for row in expanded_body:
        is_continuation = bool(merged_rows) and (
            row[0] == ""
            or merged_rows[-1][0].endswith("-")
            or all(cell == "" for cell in row[1:])
        )
        if is_continuation:
            for idx, val in enumerate(row):
                if val:
                    merged_rows[-1][idx] = _join_text_fragments(merged_rows[-1][idx], val)
        else:
            merged_rows.append(row)

    return headers, merged_rows


def extract_pdf_tables(
    pdf_path: str | Path = "data/source/Machine_Learning_Essentials.pdf",
    output_path: str | Path = "data/extracted/extracted_tables.json",
) -> list[dict[str, Any]]:
    pdf_file = Path(pdf_path)
    out_file = Path(output_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_file}")

    doc = pymupdf.open(pdf_file)
    tables_data: list[dict[str, Any]] = []
    current_section = "Preface / Overview"
    table_counter = 0

    try:
        for page_num, page in enumerate(doc, start=1):
            page_sections = _extract_sections_on_page(page)
            captions = _find_table_captions(page)

            if captions:
                detected_tables = sorted(page.find_tables().tables, key=lambda t: t.bbox[1])
                used_captions: set[int] = set()

                for table in detected_tables:
                    matched_caption = _match_caption_to_table(
                        table.bbox, captions, used_captions
                    )
                    if matched_caption is None:
                        continue

                    headers, rows = _normalize_table_rows(page, table)
                    if not headers or not rows:
                        continue

                    table_y0 = table.bbox[1]
                    table_section = current_section
                    for sec_y0, sec_title in page_sections:
                        if sec_y0 < table_y0:
                            table_section = sec_title
                        else:
                            break

                    table_counter += 1
                    tables_data.append(
                        {
                            "id": table_counter,
                            "table_number": matched_caption["label"],
                            "caption": matched_caption["caption"],
                            "section": table_section,
                            "page": page_num,
                            "headers": headers,
                            "rows": rows,
                        }
                    )

            if page_sections:
                current_section = page_sections[-1][1]
    finally:
        doc.close()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(tables_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tables_data


if __name__ == "__main__":
    results = extract_pdf_tables()
    print(f"Extracted {len(results)} tables to data/extracted/extracted_tables.json")
    for item in results:
        print(
            f"Page {item['page']} | {item['table_number']} | "
            f"{item['section']} | cols={len(item['headers'])} rows={len(item['rows'])}"
        )
