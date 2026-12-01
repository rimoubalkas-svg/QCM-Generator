
import json
import time
from pathlib import Path

from src.qcm_generator import generate_qcm
from src.improved_generator import generate_improved_qcm

BASE_DIR = Path(__file__).resolve().parent.parent

PASSAGES_FILE = BASE_DIR / "results" / "experiment_passages.json"
OUTPUT_FILE = BASE_DIR / "results" / "experiment_qcms.json"

GENERATORS = {
    "original": generate_qcm,
    "improved": generate_improved_qcm
}


def save_results(results):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)


def main():
    with open(PASSAGES_FILE, "r", encoding="utf-8") as file:
        passages = json.load(file)

    results = []

    # Resume previous successful generations if interrupted.
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)

    completed = {
        (qcm["passage_id"], qcm["method"])
        for qcm in results
    }

    total = len(passages) * len(GENERATORS)

    for passage in passages:
        for method, generator in GENERATORS.items():
            key = (passage["passage_id"], method)

            if key in completed:
                print(f"[SKIP] {key} already generated")
                continue

            print(
                f"\nGenerating {len(results) + 1}/{total} "
                f"| {passage['passage_id']} | {method}"
            )

            start = time.perf_counter()

            try:
                qcm = generator(passage["text"])

                elapsed = time.perf_counter() - start

                result = {
                    **qcm,
                    "passage_id": passage["passage_id"],
                    "chunk_id": passage["chunk_id"],
                    "method": method,
                    "source": passage["source"],
                    "page": passage["page"],
                    "source_text": passage["text"],
                    "generation_seconds": round(elapsed, 2)
                }

                results.append(result)
                completed.add(key)

                save_results(results)

                print("[OK] QCM generated")
                print("Time:", round(elapsed, 2), "seconds")

            except Exception as error:
                print("[ERROR]", error)

    print("\n===== EXPERIMENT GENERATION RESULTS =====")
    print("Expected QCMs:", total)
    print("Generated QCMs:", len(results))
    print(
        "Original:",
        sum(q["method"] == "original" for q in results)
    )
    print(
        "Improved:",
        sum(q["method"] == "improved" for q in results)
    )
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
