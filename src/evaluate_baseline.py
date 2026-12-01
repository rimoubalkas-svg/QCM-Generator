
import json
from pathlib import Path

from src.qcm_validator import build_validator, validate_qcm
from src.semantic_matching import SemanticMatcher

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

BASELINE_FILE = RESULTS_DIR / "baseline_qcms.json"
EXPERIMENT_FILE = RESULTS_DIR / "experiment_validated.json"

OUTPUT_FILE = RESULTS_DIR / "baseline_validated.json"
COMPARISON_FILE = RESULTS_DIR / "three_method_comparison.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    temporary.replace(path)


def validate_baseline():
    qcms = load_json(BASELINE_FILE)

    if not qcms:
        raise ValueError("No baseline QCMs available")

    results = (
        load_json(OUTPUT_FILE)
        if OUTPUT_FILE.exists()
        else []
    )

    completed = {
        q["passage_id"]
        for q in results
    }

    pending = [
        q for q in qcms
        if q["passage_id"] not in completed
    ]

    if pending:
        qa_model = build_validator()
        matcher = SemanticMatcher()

        for index, qcm in enumerate(pending, start=1):
            print(
                f"\nValidating baseline {index}/{len(pending)}"
            )
            print("Passage:", qcm["passage_id"])

            try:
                result = validate_qcm(
                    qcm, qa_model, matcher
                )

            except Exception as error:
                result = {
                    **qcm,
                    "validation": {
                        "accepted": False,
                        "error": str(error)
                    }
                }

            results.append(result)
            completed.add(qcm["passage_id"])

            save_json(OUTPUT_FILE, results)

            print(
                "Status:",
                "ACCEPTED"
                if result["validation"]["accepted"]
                else "REJECTED"
            )

    return results


def compare_methods(baseline_results):
    experiment = load_json(EXPERIMENT_FILE)

    baseline_ids = {
        q["passage_id"]
        for q in baseline_results
    }

    if not baseline_ids:
        raise ValueError("No shared passages")

    all_qcms = baseline_results + experiment

    comparison = {}

    for method in ["rule_based", "original", "improved"]:
        method_qcms = [
            q for q in all_qcms
            if q["method"] == method
            and q["passage_id"] in baseline_ids
        ]

        ids = [q["passage_id"] for q in method_qcms]

        if len(ids) != len(baseline_ids):
            raise ValueError(
                f"Missing questions for method: {method}"
            )

        if len(set(ids)) != len(ids):
            raise ValueError(
                f"Duplicate passages for method: {method}"
            )

        accepted = sum(
            bool(q["validation"].get("accepted", False))
            for q in method_qcms
        )

        total = len(method_qcms)
        rejected = total - accepted

        comparison[method] = {
            "total": total,
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate": round(
                accepted / total * 100, 2
            ),
            "rejection_rate": round(
                rejected / total * 100, 2
            )
        }

    report = {
        "shared_passages": len(baseline_ids),
        "comparison": comparison,
        "note": (
            "QA-filter acceptance is not human-rated "
            "QCM correctness or accuracy."
        )
    }

    save_json(COMPARISON_FILE, report)

    print("\n===== THREE-METHOD COMPARISON =====")
    print("Shared passages:", len(baseline_ids))

    for method, metrics in comparison.items():
        print(f"\n{method.upper()}")
        print("Total:", metrics["total"])
        print("Accepted:", metrics["accepted"])
        print("Rejected:", metrics["rejected"])
        print(
            "Rejection rate:",
            metrics["rejection_rate"],
            "%"
        )

    print("\nSaved to:", OUTPUT_FILE)
    print("Comparison saved to:", COMPARISON_FILE)


def main():
    baseline_results = validate_baseline()
    compare_methods(baseline_results)


if __name__ == "__main__":
    main()
