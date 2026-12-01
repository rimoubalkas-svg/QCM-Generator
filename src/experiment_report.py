
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

EXPERIMENT_FILE = RESULTS_DIR / "experiment_validated.json"
BASELINE_FILE = RESULTS_DIR / "baseline_validated.json"
ABLATION_FILE = RESULTS_DIR / "ablation_results.json"

REPORT_FILE = RESULTS_DIR / "scientific_report.json"
SUMMARY_FILE = RESULTS_DIR / "scientific_summary.csv"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def summarize(qcms):
    total = len(qcms)

    accepted = sum(
        q["validation"].get("accepted", False)
        for q in qcms
    )

    rejected = total - accepted

    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "acceptance_rate": round(
            100 * accepted / total, 2
        ) if total else 0,
        "rejection_rate": round(
            100 * rejected / total, 2
        ) if total else 0
    }


def create_chart(labels, values, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    bars = ax.bar(labels, values)

    ax.set_title(title)
    ax.set_ylabel("Rejection rate (%)")
    ax.set_ylim(0, 110)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value:.2f}%",
            ha="center"
        )

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    experiment = load_json(EXPERIMENT_FILE)
    baseline = load_json(BASELINE_FILE)
    ablation = load_json(ABLATION_FILE)

    if len(experiment) != 60:
        raise ValueError("Expected 60 LLM QCMs")

    methods = Counter(
        q["method"] for q in experiment
    )

    if methods != {"original": 30, "improved": 30}:
        raise ValueError("Invalid experiment distribution")

    # Full evaluation: 30 QCMs per LLM approach.
    full_comparison = {}

    for method in ["original", "improved"]:
        questions = [
            q for q in experiment
            if q["method"] == method
        ]
        full_comparison[method] = summarize(questions)

    # Fair comparison on baseline-supported passages.
    shared_ids = {
        q["passage_id"] for q in baseline
    }

    shared_comparison = {}

    all_qcms = baseline + experiment

    for method in ["rule_based", "original", "improved"]:
        questions = [
            q for q in all_qcms
            if q["method"] == method
            and q["passage_id"] in shared_ids
        ]

        if len(questions) != len(shared_ids):
            raise ValueError(
                f"Incomplete shared comparison: {method}"
            )

        shared_comparison[method] = summarize(questions)

    baseline_coverage = round(
        len(shared_ids) / 30 * 100, 2
    )

    report = {
        "project": "TALN - Generation de QCM",
        "source_documents": 5,
        "experimental_passages": 30,
        "llm_generated_qcms": 60,
        "baseline_generated_qcms": len(baseline),
        "baseline_coverage_percent": baseline_coverage,
        "full_llm_comparison": full_comparison,
        "shared_comparison": shared_comparison,
        "ablation_results": ablation["results"],
        "human_evaluation": "PENDING",
        "interpretation_warning": (
            "Automatic rejection rates are not factual "
            "accuracy measurements. Human evaluation is required."
        )
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    rows = []

    for method, metrics in shared_comparison.items():
        rows.append({
            "method": method,
            **metrics
        })

    with open(
        SUMMARY_FILE,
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

    create_chart(
        ["Original", "Improved"],
        [
            full_comparison["original"]["rejection_rate"],
            full_comparison["improved"]["rejection_rate"]
        ],
        "QA validation - 60 QCM experiment",
        "full_comparison.png"
    )

    create_chart(
        ["Rule-based", "Original", "Improved"],
        [
            shared_comparison[method]["rejection_rate"]
            for method in ["rule_based", "original", "improved"]
        ],
        "QA validation - 13 shared passages",
        "three_method_comparison.png"
    )

    print("\n===== SCIENTIFIC EXPERIMENT REPORT =====")

    print("\nFULL LLM COMPARISON")

    for method, metrics in full_comparison.items():
        print(
            f"{method}: {metrics['accepted']}/"
            f"{metrics['total']} accepted; "
            f"{metrics['rejection_rate']}% rejected"
        )

    print("\nTHREE-METHOD COMPARISON")

    for method, metrics in shared_comparison.items():
        print(
            f"{method}: {metrics['accepted']}/"
            f"{metrics['total']} accepted; "
            f"{metrics['rejection_rate']}% rejected"
        )

    print("\nBaseline coverage:", baseline_coverage, "%")
    print("Human evaluation: PENDING")

    print("\nSaved:")
    print(REPORT_FILE)
    print(SUMMARY_FILE)
    print(FIGURES_DIR / "full_comparison.png")
    print(FIGURES_DIR / "three_method_comparison.png")


if __name__ == "__main__":
    main()
