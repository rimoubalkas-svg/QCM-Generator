
import json
import random
from collections import defaultdict
from pathlib import Path

from src.qcm_generator import generate_qcm

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
OUTPUT_FILE = BASE_DIR / "results" / "generated_qcms.json"

QUESTIONS_TO_GENERATE = 10


def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    groups = defaultdict(list)

    for chunk in chunks:
        if len(chunk["text"].split()) >= 80:
            groups[chunk["source"]].append(chunk)

    random.seed(42)

    # Select passages from all available course documents.
    selected = []

    sources = sorted(groups)

    while len(selected) < QUESTIONS_TO_GENERATE:
        added = False

        for source in sources:
            if groups[source]:
                chunk = random.choice(groups[source])
                groups[source].remove(chunk)
                selected.append(chunk)
                added = True

                if len(selected) >= QUESTIONS_TO_GENERATE:
                    break

        if not added:
            break

    generated = []

    for index, chunk in enumerate(selected, start=1):
        print(f"\nGenerating QCM {index}/{len(selected)}")
        print(f"Source: {chunk['source']}")

        try:
            qcm = generate_qcm(chunk["text"])

            qcm["source"] = chunk["source"]
            qcm["page"] = chunk["page"]
            qcm["chunk_id"] = chunk["chunk_id"]
            qcm["source_text"] = chunk["text"]

            generated.append(qcm)
            print("[OK] QCM generated")

        except Exception as error:
            print(f"[ERROR] {error}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(generated, file, ensure_ascii=False, indent=2)

    print("\nGeneration completed")
    print("Successful QCMs:", len(generated))
    print("Requested QCMs:", QUESTIONS_TO_GENERATE)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
