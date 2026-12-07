
import fitz
import json
from pathlib import Path

PDF_PATH = Path("data/source/Machine_Learning_Essentials.pdf")
OUTPUT_PATH = Path("data/extracted/extracted_text.json")


def extract_pdf_text():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    document = fitz.open(PDF_PATH)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        page_data = {
            "page": page_number,
            "text": text
        }

        pages.append(page_data)

        print(f"Extracted page {page_number}/{len(document)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(pages, file, ensure_ascii=False, indent=2)

    document.close()

    print("\nExtraction completed!")
    print(f"Total pages: {len(pages)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    extract_pdf_text()
