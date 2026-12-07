import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pymupdf


DEFAULT_VISION_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.7-flash",
)


def _extract_sections_on_page(page: pymupdf.Page) -> list[tuple[float, str]]:
    """Extract numbered section headings (e.g., '6.1 k-Nearest Neighbours')."""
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

    heading_lines.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, str]]] = []
    for item in heading_lines:
        if clusters and abs(item[0] - clusters[-1][0][0]) <= 3.0:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    sections: list[tuple[float, str]] = []
    for cluster in clusters:
        cluster.sort(key=lambda item: item[1])
        y0 = min(item[0] for item in cluster)
        merged = re.sub(r"\s+", " ", " ".join(item[2] for item in cluster)).strip()
        if re.match(r"^(\d+\.\d+|A\.\d+)\s+.+", merged):
            sections.append((y0, merged))
    return sections


def _find_figure_captions(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Find 'Figure X.Y.Z. ...' caption blocks with their bounding boxes."""
    captions: list[dict[str, Any]] = []
    pattern = re.compile(r"^(Figure\s+(?:\d+\.\d+\.\d+|A\.\d+\.\d+))\.\s+(.+)$", re.DOTALL)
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


def _compute_figure_crop_rect(
    page: pymupdf.Page,
    caption_y0: float,
    caption_y1: float,
    prev_caption_y1: float | None = None,
) -> pymupdf.Rect:
    """Compute a tight bounding rectangle covering the figure above its caption and the caption."""
    page_rect = page.rect
    min_y = (prev_caption_y1 + 10.0) if prev_caption_y1 is not None else 42.0

    drawings = [
        d["rect"]
        for d in page.get_drawings()
        if not (d["rect"].y0 < 45.0 and d["rect"].height < 3.0 and d["rect"].width > 250.0)
        and (d["rect"].width > 2.0 or d["rect"].height > 2.0)
        and d["rect"].y1 <= caption_y0 + 2.0
        and d["rect"].y0 >= min_y - 5.0
    ]
    drawings.sort(key=lambda r: r.y1, reverse=True)

    fig_y0 = caption_y0
    started = False
    for rect in drawings:
        if not started:
            if caption_y0 - rect.y1 < 55.0:
                fig_y0 = rect.y0
                started = True
        elif fig_y0 - rect.y1 < 40.0:
            fig_y0 = min(fig_y0, rect.y0)
        else:
            break

    top_y = max(min_y, fig_y0 - 16.0)
    bottom_y = min(page_rect.height - 20.0, caption_y1 + 6.0)
    left_x = max(25.0, page_rect.x0 + 25.0)
    right_x = min(page_rect.width - 25.0, page_rect.x1 - 25.0)
    return pymupdf.Rect(left_x, top_y, right_x, bottom_y)


def _load_cached_descriptions(cache_path: Path) -> dict[str, str]:
    if not cache_path.exists():
        return {}
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items() if str(v).strip()}
    return {}


def _create_vision_client() -> Any | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set; skipping vision description.", flush=True)
        return None
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=25_000),
    )


def _describe_image_with_vision(
    client: Any,
    image_path: Path,
    caption: str,
    section: str,
) -> str:
    if client is None:
        return ""

    from google.genai import types

    env_model = os.getenv("GEMINI_VISION_MODEL", "").strip()
    candidate_models = list(
        dict.fromkeys(([env_model] if env_model else []) + list(DEFAULT_VISION_MODELS))
    )
    image_bytes = image_path.read_bytes()

    prompt = (
        "You are analysing a figure from a Machine Learning textbook.\n"
        f"Section: {section}\n"
        f"Caption: {caption}\n"
        "Describe every visible detail in the figure thoroughly and factually based strictly on the image: "
        "all node labels, arrows, branches, thresholds, decision outcomes (e.g. yes/no, Approve/Reject), "
        "axis labels, tick values, curve names, legends, colours/styles, and the key takeaway."
    )

    for model_name in candidate_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        prompt,
                    ],
                )
                text = (response.text or "").strip()
                if text:
                    return text
            except Exception as exc:
                print(
                    f"Vision API error for {image_path.name} ({model_name}, "
                    f"attempt {attempt + 1}/2): {type(exc).__name__}: {exc}",
                    flush=True,
                )
                if attempt == 0:
                    time.sleep(1.5)
    return ""


def analyze_pdf_figures(
    pdf_path: str | Path = "data/source/Machine_Learning_Essentials.pdf",
    figures_dir: str | Path = "data/figures",
    output_path: str | Path = "data/extracted/extracted_figures.json",
    cache_path: str | Path = "data/extracted/figure_descriptions_cache.json",
    use_vision_api: bool = True,
    dpi: int = 200,
    clean_figures_dir: bool = True,
) -> list[dict[str, Any]]:
    pdf_file = Path(pdf_path)
    fig_dir = Path(figures_dir)
    out_file = Path(output_path)
    cache_file = Path(cache_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_file}")

    fig_dir.mkdir(parents=True, exist_ok=True)
    if clean_figures_dir:
        for old_png in fig_dir.glob("*.png"):
            old_png.unlink()

    cached_descriptions = _load_cached_descriptions(cache_file)
    vision_client = _create_vision_client() if use_vision_api else None

    doc = pymupdf.open(pdf_file)
    figures_data: list[dict[str, Any]] = []
    current_section = "Preface / Overview"
    figure_counter = 0

    try:
        for page_num, page in enumerate(doc, start=1):
            page_sections = _extract_sections_on_page(page)
            captions = _find_figure_captions(page)

            prev_caption_y1: float | None = None
            for cap in captions:
                figure_counter += 1
                label = cap["label"]
                full_caption = cap["caption"]

                fig_section = current_section
                for sec_y0, sec_title in page_sections:
                    if sec_y0 < cap["y0"]:
                        fig_section = sec_title
                    else:
                        break

                crop_rect = _compute_figure_crop_rect(
                    page, cap["y0"], cap["y1"], prev_caption_y1
                )
                prev_caption_y1 = cap["y1"]

                safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
                fig_img_path = fig_dir / f"{safe_label}_p{page_num:02d}.png"
                pix = page.get_pixmap(dpi=dpi, clip=crop_rect)
                pix.save(str(fig_img_path))

                description = cached_descriptions.get(label, "").strip()
                if not description and use_vision_api:
                    description = _describe_image_with_vision(
                        vision_client, fig_img_path, full_caption, fig_section
                    )
                    if description:
                        cached_descriptions[label] = description
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(
                            json.dumps(cached_descriptions, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )

                print(
                    f"[{figure_counter:02d}] Page {page_num:2d} | {label:12s} | "
                    f"desc={'yes' if description else 'no'}",
                    flush=True,
                )

                figures_data.append(
                    {
                        "id": figure_counter,
                        "figure_number": label,
                        "caption": full_caption,
                        "section": fig_section,
                        "page": page_num,
                        "image_path": str(fig_img_path),
                        "description": description,
                    }
                )

            if page_sections:
                current_section = page_sections[-1][1]
    finally:
        doc.close()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(figures_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return figures_data


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    results = analyze_pdf_figures()
    print(f"Processed {len(results)} figures to data/extracted/extracted_figures.json")
