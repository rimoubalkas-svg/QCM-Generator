
import json
from collections import defaultdict
from pathlib import Path

from src.qcm_validator import build_validator, validate_qcm
from src.semantic_matching import SemanticMatcher

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "experiment_qcms.json"
OUTPUT_FILE = RESULTS_DIR / "experiment_validated.json"


def save_results(results):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary = OUTPUT_FILE.with_suffix(".tmp")

    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    temporary.replace(OUTPUT_FILE)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    if len(qcms) != 60:
        raise ValueError(
            f"Expected 60 QCMs, found {len(qcms)}"
        )

    results = []

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)

    completed = {
        (q["passage_id"], q["method"])
        for q in results
    }

    pending = [
        q for q in qcms
        if (q["passage_id"], q["method"]) not in completed
    ]

    if pending:
        qa_model = build_validator()
        matcher = SemanticMatcher()

        for index, qcm in enumerate(pending, start=1):
            print(f"\nValidating {index}/{len(pending)}")
            print("Passage:", qcm["passage_id"])
            print("Method:", qcm["method"])

            try:
                result = validate_qcm(qcm, qa_model, matcher)

            except Exception as error:
                result = {
                    **qcm,
                    "validation": {
                        "accepted": False,
                        "error": str(error)
                    }
                }

            results.append(result)
            completed.add((qcm["passage_id"], qcm["method"]))

            save_results(results)

            print(
                "Status:",
                "ACCEPTED"
                if result["validation"]["accepted"]
                else "REJECTED"
            )

    grouped = defaultdict(list)

    for item in results:
        grouped[item["method"]].append(
            item["validation"]["accepted"]
        )

    print("\n===== EXPERIMENT VALIDATION RESULTS =====")
    print("Total:", len(results))

    for method in sorted(grouped):
        values = grouped[method]
        accepted = sum(values)
        rejected = len(values) - accepted

        print(f"\n{method.upper()}")
        print("Total:", len(values))
        print("Accepted:", accepted)
        print("Rejected:", rejected)
        print(
            "Rejection rate:",
            round(rejected / len(values) * 100, 2),
            "%"
        )

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
