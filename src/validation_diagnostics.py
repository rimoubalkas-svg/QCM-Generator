
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "experiment_validated.json"
OUTPUT_JSON = RESULTS_DIR / "validation_diagnostics.json"
OUTPUT_CSV = RESULTS_DIR / "validation_diagnostics.csv"

CHECKS = [
    "answer_match",
    "unique_options",
    "no_distractor_match"
]

CONFIDENCE_THRESHOLD = 0.10


def get_failed_checks(validation):
    failed = []

    if validation.get("error"):
        return ["validation_error"]

    for check in CHECKS:
        if validation.get(check) is not True:
            failed.append(check)

    confidence = validation.get("qa_confidence")

    if confidence is None:
        failed.append("missing_confidence")
    elif float(confidence) < CONFIDENCE_THRESHOLD:
        failed.append("low_confidence")

    return failed


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    if len(qcms) != 60:
        raise ValueError(
            f"Expected 60 QCMs, found {len(qcms)}"
        )

    counts = defaultdict(Counter)
    rows = []

    for qcm in qcms:
        method = qcm["method"]
        validation = qcm["validation"]

        failed_checks = get_failed_checks(validation)

        for check in failed_checks:
            counts[method][check] += 1

        rows.append({
            "passage_id": qcm["passage_id"],
            "method": method,
            "source": qcm["source"],
            "question": qcm["question"],
            "correct_answer": qcm["options"][
                qcm["correct_answer"]
            ],
            "qa_answer": validation.get("qa_answer", ""),
            "qa_confidence": validation.get(
                "qa_confidence", ""
            ),
            "answer_match": validation.get(
                "answer_match", ""
            ),
            "unique_options": validation.get(
                "unique_options", ""
            ),
            "no_distractor_match": validation.get(
                "no_distractor_match", ""
            ),
            "accepted": validation.get("accepted", False),
            "failed_checks": ", ".join(failed_checks)
        })

    with open(
        OUTPUT_CSV,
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

    report = {
        "total": len(qcms),
        "failure_counts": {
            method: dict(counter)
            for method, counter in counts.items()
        },
        "questions": rows
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== VALIDATION DIAGNOSTICS =====")

    for method in ["original", "improved"]:
        print(f"\n{method.upper()}")

        method_total = sum(
            q["method"] == method for q in qcms
        )

        print("Total QCMs:", method_total)

        for check, count in counts[method].most_common():
            print(
                f"{check}: {count}/{method_total} "
                f"({count / method_total * 100:.2f}%)"
            )

    print("\nSaved to:", OUTPUT_JSON)
    print("Saved to:", OUTPUT_CSV)

    print(
        "\nNOTE: Failure counts can overlap because "
        "one QCM may fail multiple checks."
    )


if __name__ == "__main__":
    main()
