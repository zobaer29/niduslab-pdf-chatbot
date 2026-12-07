
import fitz
from pathlib import Path


PDF_PATH = Path("data/source/Machine_Learning_Essentials.pdf")


def extract_pdf_text():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    document = fitz.open(PDF_PATH)

    print(f"Total pages: {len(document)}")

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        print(f"\n{'=' * 50}")
        print(f"PAGE {page_number}")
        print(f"{'=' * 50}")
        print(text[:1500])

    document.close()


if __name__ == "__main__":
    extract_pdf_text()
