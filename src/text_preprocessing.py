
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "chunks.json"


def normalize_text(text):
    """Normalize whitespace without removing course content."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(text, chunk_size=1000, overlap=150):
    """Split text into overlapping character-based chunks."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk_size or overlap")

    text = normalize_text(text)
    chunks = []

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


def process_documents():
    all_chunks = []

    # Ignore the generated chunks file.
    json_files = sorted(
        p for p in PROCESSED_DIR.glob("*.json")
        if p.name != OUTPUT_FILE.name
    )

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as file:
            document = json.load(file)

        document_count = 0

        for page in document["pages"]:
            chunks = split_into_chunks(page["text"])

            for chunk in chunks:
                all_chunks.append({
                    "chunk_id": len(all_chunks) + 1,
                    "source": document["document"],
                    "page": page["page"],
                    "text": chunk
                })

                document_count += 1

        print(
            f"[OK] {document['document']}: "
            f"{document_count} chunks"
        )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_documents()
