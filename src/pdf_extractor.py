
import pymupdf as fitz
import json
import re
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def clean_text(text):
    """Remove unnecessary spaces and empty lines."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(pdf_path):
    """Extract text from every page of a PDF."""
    pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text"))

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return {
        "document": pdf_path.name,
        "total_pages": len(pages),
        "pages": pages
    }


def process_all_pdfs():
    """Extract all PDFs and save their text as JSON."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw/")
        return

    for pdf_path in pdf_files:
        try:
            result = extract_pdf(pdf_path)

            output_path = PROCESSED_DIR / f"{pdf_path.stem}.json"

            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(result, file, ensure_ascii=False, indent=2)

            print(
                f"[OK] {pdf_path.name}: "
                f"{result['total_pages']} pages with text"
            )

        except Exception as error:
            print(f"[ERROR] {pdf_path.name}: {error}")


if __name__ == "__main__":
    process_all_pdfs()
