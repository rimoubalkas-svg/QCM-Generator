
import json
import csv
from collections import defaultdict, Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "experiment_validated.json"
OUTPUT_JSON = RESULTS_DIR / "ablation_results.json"
OUTPUT_CSV = RESULTS_DIR / "ablation_results.csv"

SIMILARITY_THRESHOLD = 0.75
CONFIDENCE_THRESHOLD = 0.10

CONFIGURATIONS = [
    "full",
    "without_confidence",
    "without_distractor_check",
    "lower_confidence"
]


def evaluate_configuration(validation, configuration):
    """Recalculate acceptance using stored model outputs."""

    if "error" in validation:
        return False

    required = [
        "qa_confidence",
        "similarities",
        "answer_match",
        "unique_options",
        "no_distractor_match"
    ]

    if any(key not in validation for key in required):
        raise ValueError(
            "Missing validation fields: "
            + ", ".join(
                key for key in required
                if key not in validation
            )
        )

    confidence = float(validation["qa_confidence"])
    answer_match = bool(validation["answer_match"])
    unique_options = bool(validation["unique_options"])
    distractors_valid = bool(
        validation["no_distractor_match"]
    )

    if configuration == "full":
        return (
            confidence >= CONFIDENCE_THRESHOLD
            and answer_match
            and unique_options
            and distractors_valid
        )

    if configuration == "without_confidence":
        return (
            answer_match
            and unique_options
            and distractors_valid
        )

    if configuration == "without_distractor_check":
        return (
            confidence >= CONFIDENCE_THRESHOLD
            and answer_match
            and unique_options
        )

    if configuration == "lower_confidence":
        return (
            confidence >= 0.05
            and answer_match
            and unique_options
            and distractors_valid
        )

    raise ValueError(f"Unknown configuration: {configuration}")


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    if len(qcms) != 60:
        raise ValueError("Expected exactly 60 QCMs")

    methods = Counter(q["method"] for q in qcms)

    if methods != {"original": 30, "improved": 30}:
        raise ValueError(
            f"Unexpected method distribution: {methods}"
        )

    grouped = defaultdict(list)
    decisions = []

    for qcm in qcms:
        method = qcm["method"]
        validation = qcm["validation"]

        for configuration in CONFIGURATIONS:
            accepted = evaluate_configuration(
                validation,
                configuration
            )

            grouped[(method, configuration)].append(accepted)

            decisions.append({
                "passage_id": qcm["passage_id"],
                "method": method,
                "configuration": configuration,
                "accepted": accepted
            })

    results = []

    for (method, configuration), values in sorted(
        grouped.items()
    ):
        total = len(values)
        accepted = sum(values)
        rejected = total - accepted

        results.append({
            "method": method,
            "configuration": configuration,
            "total": total,
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate": round(
                accepted / total * 100, 2
            ),
            "rejection_rate": round(
                rejected / total * 100, 2
            )
        })

    # Verify the full configuration reproduces
    # the original validator's saved decisions.
    for qcm in qcms:
        actual = evaluate_configuration(
            qcm["validation"], "full"
        )
        saved = bool(qcm["validation"]["accepted"])

        if actual != saved:
            raise ValueError(
                "Full configuration does not match "
                f"saved result for {qcm['passage_id']} "
                f"({qcm['method']})"
            )

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(
            {
                "configurations": {
                    "full": "All validation checks",
                    "without_confidence": "Remove confidence threshold",
                    "without_distractor_check": "Remove distractor check",
                    "lower_confidence": "Use confidence threshold 0.05"
                },
                "results": results,
                "decisions": decisions
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n===== ABLATION STUDY RESULTS =====")

    for result in results:
        print(
            f"{result['method']:10s} | "
            f"{result['configuration']:26s} | "
            f"Accepted: {result['accepted']:2d}/"
            f"{result['total']} | "
            f"Rejected: {result['rejection_rate']}%"
        )

    print("\nSaved to:", OUTPUT_JSON)
    print("Saved to:", OUTPUT_CSV)

    print(
        "\nNOTE: These are acceptance rates, "
        "not measures of factual accuracy."
    )


if __name__ == "__main__":
    main()
