
import json
from pathlib import Path

from src.question_quality import check_question_quality

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results" / "validated_qcms.json"
OUTPUT_FILE = BASE_DIR / "results" / "quality_checked_qcms.json"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    results = []

    for index, qcm in enumerate(qcms, start=1):
        print(f"\nChecking QCM {index}/{len(qcms)}")

        try:
            quality = check_question_quality(qcm)

            result = {
                **qcm,
                "quality": quality
            }

            results.append(result)

            print("Question:", qcm["question"])
            print("Self-contained:", quality["self_contained"])
            print("Quality passed:", quality["quality_passed"])
            print("Reason:", quality.get("reason", ""))

        except Exception as error:
            print("Error:", error)

            results.append({
                **qcm,
                "quality": {
                    "quality_passed": False,
                    "error": str(error)
                }
            })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    accepted = sum(
        item["quality"]["quality_passed"]
        for item in results
    )

    print("\n===== QUALITY CHECK RESULTS =====")
    print("Total:", len(results))
    print("Quality passed:", accepted)
    print("Quality rejected:", len(results) - accepted)

    if results:
        print(
            "Quality rejection rate:",
            round((len(results) - accepted) / len(results) * 100, 2),
            "%"
        )

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
