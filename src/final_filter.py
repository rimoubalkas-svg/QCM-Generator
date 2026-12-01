
import json
from pathlib import Path

from src.question_quality import check_question_quality

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results" / "validated_qcms.json"
OUTPUT_FILE = BASE_DIR / "results" / "final_filtered_qcms.json"


def save_results(results):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    results = []

    for index, qcm in enumerate(qcms, start=1):
        print(f"\nProcessing QCM {index}/{len(qcms)}")

        qa_passed = qcm.get("validation", {}).get(
            "accepted", False
        )

        try:
            quality = check_question_quality(qcm)
            quality_passed = quality["quality_passed"]

        except Exception as error:
            quality = {
                "quality_passed": False,
                "error": str(error)
            }
            quality_passed = False

        final_accepted = qa_passed and quality_passed

        result = {
            **qcm,
            "quality": quality,
            "final_validation": {
                "qa_passed": qa_passed,
                "quality_passed": quality_passed,
                "accepted": final_accepted
            }
        }

        results.append(result)

        print("QA passed:", qa_passed)
        print("Quality passed:", quality_passed)
        print(
            "Final status:",
            "ACCEPTED" if final_accepted else "REJECTED"
        )

        # Save progress even if execution is interrupted later.
        save_results(results)

    accepted = sum(
        item["final_validation"]["accepted"]
        for item in results
    )

    rejected = len(results) - accepted

    print("\n===== FINAL FILTER RESULTS =====")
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
