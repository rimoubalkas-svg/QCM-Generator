
import json
import random
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
OUTPUT_FILE = BASE_DIR / "results" / "experiment_passages.json"

TOTAL_PASSAGES = 30
RANDOM_SEED = 42
MIN_WORDS = 30


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    grouped = defaultdict(list)

    for chunk in chunks:
        if len(chunk["text"].split()) >= MIN_WORDS:
            grouped[chunk["source"]].append(chunk)

    print("===== AVAILABLE PASSAGES =====")

    for source in sorted(grouped):
        print(f"{source}: {len(grouped[source])} passages")

    if len(grouped) != 5:
        raise ValueError(
            f"Expected 5 sources, found {len(grouped)}"
        )

    rng = random.Random(RANDOM_SEED)
    sources = sorted(grouped)

    # Aim for balanced coverage without requiring
    # more passages than a source actually contains.
    quotas = {
        source: min(
            TOTAL_PASSAGES // len(sources),
            len(grouped[source])
        )
        for source in sources
    }

    remaining = TOTAL_PASSAGES - sum(quotas.values())

    while remaining > 0:
        eligible = [
            source for source in sources
            if quotas[source] < len(grouped[source])
        ]

        if not eligible:
            raise ValueError(
                "Not enough eligible passages to reach target"
            )

        # Allocate to the least represented source first.
        source = min(eligible, key=lambda s: (quotas[s], s))

        quotas[source] += 1
        remaining -= 1

    selected = []

    for source in sources:
        candidates = sorted(
            grouped[source],
            key=lambda item: item["chunk_id"]
        )

        sampled = rng.sample(candidates, quotas[source])

        for chunk in sampled:
            selected.append({
                "passage_id": f"P{len(selected) + 1:03d}",
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "word_count": len(chunk["text"].split()),
                "text": chunk["text"]
            })

        print(f"[OK] {source}: {len(sampled)} selected")

    if len(selected) != TOTAL_PASSAGES:
        raise ValueError("Unexpected passage count")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            selected,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== EXPERIMENT DATASET =====")
    print("Sources:", len(sources))
    print("Passages:", len(selected))
    print("Planned QCMs:", len(selected) * 2)
    print("Random seed:", RANDOM_SEED)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
