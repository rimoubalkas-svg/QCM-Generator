
import json
from pathlib import Path

from src.question_quality import check_question_quality

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results" / "improved_qcms.json"
OUTPUT_FILE = BASE_DIR / "results" / "improved_quality_results.json"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    results = []

    for index, qcm in enumerate(qcms, start=1):
        print(f"\nEvaluating improved QCM {index}/{len(qcms)}")

        try:
            quality = check_question_quality(qcm)

            result = {
                **qcm,
                "quality": quality
            }

            print("Question:", qcm["question"])
            print("Quality passed:", quality["quality_passed"])
            print("Reason:", quality.get("reason", ""))

        except Exception as error:
            print("Error:", error)

            result = {
                **qcm,
                "quality": {
                    "quality_passed": False,
                    "error": str(error)
                }
            }

        results.append(result)

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)

    accepted = sum(
        item["quality"]["quality_passed"]
        for item in results
    )

    rejected = len(results) - accepted

    print("\n===== IMPROVED QUALITY RESULTS =====")
    print("Total:", len(results))
    print("Accepted:", accepted)
    print("Rejected:", rejected)

    if results:
        print(
            "Rejection rate:",
            round(rejected / len(results) * 100, 2),
            "%"
        )

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
