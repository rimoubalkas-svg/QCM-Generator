
import csv
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "experiment_validated.json"
OUTPUT_FILE = RESULTS_DIR / "error_analysis.csv"

EXAMPLES_PER_METHOD = 10


def classify_failure(validation):
    if validation.get("error"):
        return "validation_error"

    reasons = []

    if not validation.get("answer_match", False):
        reasons.append("answer_mismatch")

    if validation.get("qa_confidence", 0) < 0.10:
        reasons.append("low_confidence")

    if not validation.get("no_distractor_match", False):
        reasons.append("distractor_conflict")

    if not validation.get("unique_options", False):
        reasons.append("duplicate_options")

    return ", ".join(reasons) if reasons else "none"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    if len(qcms) != 60:
        raise ValueError("Expected 60 experimental QCMs")

    selected = []
    failure_counts = Counter()

    for method in ["original", "improved"]:
        rejected = [
            qcm for qcm in qcms
            if qcm["method"] == method
            and not qcm["validation"].get("accepted", False)
        ]

        # Prioritize examples with the highest QA confidence.
        # These can be useful for inspecting confident mismatches.
        rejected.sort(
            key=lambda q: q["validation"].get(
                "qa_confidence", 0
            ),
            reverse=True
        )

        for qcm in rejected[:EXAMPLES_PER_METHOD]:
            validation = qcm["validation"]

            correct_letter = qcm["correct_answer"]
            correct_text = qcm["options"][correct_letter]

            similarities = validation.get("similarities", {})

            failure = classify_failure(validation)
            failure_counts.update(failure.split(", "))

            selected.append({
                "passage_id": qcm["passage_id"],
                "method": method,
                "source": qcm["source"],
                "page": qcm["page"],
                "question": qcm["question"],
                "correct_letter": correct_letter,
                "expected_answer": correct_text,
                "qa_predicted_answer": validation.get(
                    "qa_answer", ""
                ),
                "qa_confidence": validation.get(
                    "qa_confidence", ""
                ),
                "correct_similarity": similarities.get(
                    correct_letter, ""
                ),
                "failure_reasons": failure,
                "source_text": qcm["source_text"],
                "human_error_category": "",
                "human_comments": ""
            })

    if not selected:
        raise ValueError("No rejected questions found")

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(selected[0].keys()),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(selected)

    print("\n===== ERROR ANALYSIS =====")
    print("Examples selected:", len(selected))

    for method in ["original", "improved"]:
        print(f"\n===== {method.upper()} =====")

        examples = [
            item for item in selected
            if item["method"] == method
        ]

        for item in examples:
            print("\nPassage:", item["passage_id"])
            print("Question:", item["question"])
            print("Expected:", item["expected_answer"])
            print("QA predicted:", item["qa_predicted_answer"])
            print("Confidence:", item["qa_confidence"])
            print("Reasons:", item["failure_reasons"])

    print("\n===== FAILURE COUNTS IN SAMPLE =====")

    for reason, count in failure_counts.most_common():
        print(f"{reason}: {count}")

    print("\nSaved to:", OUTPUT_FILE)
    print(
        "Human error categories are intentionally blank "
        "and must be annotated manually."
    )


if __name__ == "__main__":
    main()
