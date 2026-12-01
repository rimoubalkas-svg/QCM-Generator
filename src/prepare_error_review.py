
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "error_analysis.csv"
QCMS_FILE = RESULTS_DIR / "experiment_validated.json"
OUTPUT_FILE = RESULTS_DIR / "error_review.csv"

CATEGORIES = {
    "false_rejection": "Valid QCM rejected by validator",
    "correct_rejection": "Invalid QCM correctly rejected",
    "uncertain": "Insufficient evidence to decide"
}


def main():
    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        examples = list(csv.DictReader(file, delimiter=";"))

    with open(QCMS_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    lookup = {
        (q["passage_id"], q["method"]): q
        for q in qcms
    }

    rows = []

    for example in examples:
        key = (example["passage_id"], example["method"])

        if key not in lookup:
            raise ValueError(f"Missing QCM: {key}")

        qcm = lookup[key]

        rows.append({
            "passage_id": qcm["passage_id"],
            "method": qcm["method"],
            "question": qcm["question"],
            "option_A": qcm["options"]["A"],
            "option_B": qcm["options"]["B"],
            "option_C": qcm["options"]["C"],
            "option_D": qcm["options"]["D"],
            "correct_answer": qcm["correct_answer"],
            "qa_prediction": qcm["validation"].get(
                "qa_answer", ""
            ),
            "failure_reasons": example["failure_reasons"],
            "source_text": qcm["source_text"],
            "review_category": "",
            "error_type": "",
            "review_comments": ""
        })

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            "error_review.csv already exists. "
            "Existing annotations will not be overwritten."
        )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== ERROR REVIEW DATASET =====")
    print("Questions:", len(rows))
    print("Review categories:", ", ".join(CATEGORIES))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
