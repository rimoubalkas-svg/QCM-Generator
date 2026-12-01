
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BASE_DIR = Path(__file__).resolve().parent.parent
REVIEW_DIR = BASE_DIR / "results" / "human_review"

EVALUATOR_1 = REVIEW_DIR / "evaluator_1.csv"
EVALUATOR_2 = REVIEW_DIR / "evaluator_2.csv"
MAPPING_FILE = REVIEW_DIR / "method_mapping.json"

OUTPUT_FILE = REVIEW_DIR / "human_evaluation_results.json"

METRICS = [
    "clarity_1_5",
    "difficulty_1_5",
    "unique_correct_0_1",
    "factually_correct_0_1",
    "self_contained_0_1"
]


def load_evaluation(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    if df["qcm_id"].duplicated().any():
        raise ValueError(f"Duplicate QCM IDs in {path.name}")

    return df


def validate_scores(df, evaluator_name):
    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce"
        )

        if df[metric].isna().any():
            raise ValueError(
                f"{evaluator_name}: missing or invalid {metric}"
            )

        if metric.endswith("_1_5"):
            valid = df[metric].isin([1, 2, 3, 4, 5])
        else:
            valid = df[metric].isin([0, 1])

        if not valid.all():
            raise ValueError(
                f"{evaluator_name}: invalid values in {metric}"
            )


def main():
    df1 = load_evaluation(EVALUATOR_1)
    df2 = load_evaluation(EVALUATOR_2)

    if len(df1) != 60 or len(df2) != 60:
        raise ValueError("Both evaluators must rate 60 questions")

    validate_scores(df1, "Evaluator 1")
    validate_scores(df2, "Evaluator 2")

    merged = df1.merge(
        df2,
        on="qcm_id",
        suffixes=("_e1", "_e2"),
        validate="one_to_one"
    )

    if len(merged) != 60:
        raise ValueError("Question IDs do not match")

    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        mapping = pd.DataFrame(json.load(file))

    merged = merged.merge(
        mapping[["qcm_id", "method"]],
        on="qcm_id",
        validate="one_to_one"
    )

    agreement = {}

    for metric in METRICS:
        score1 = merged[f"{metric}_e1"].astype(int)
        score2 = merged[f"{metric}_e2"].astype(int)

        # Quadratic weighting for ordinal 1–5 scores.
        weights = (
            "quadratic" if metric.endswith("_1_5") else None
        )

        kappa = cohen_kappa_score(
            score1,
            score2,
            weights=weights
        )

        agreement[metric] = (
            None if np.isnan(kappa) else round(float(kappa), 4)
        )

    method_results = {}

    for method, group in merged.groupby("method"):
        method_results[method] = {}

        for metric in METRICS:
            values = pd.concat([
                group[f"{metric}_e1"],
                group[f"{metric}_e2"]
            ])

            method_results[method][metric] = round(
                float(values.mean()), 4
            )

    results = {
        "total_questions": len(merged),
        "evaluators": 2,
        "agreement_cohen_kappa": agreement,
        "method_results": method_results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("\n===== HUMAN EVALUATION RESULTS =====")

    print("\nInter-rater agreement:")
    for metric, value in agreement.items():
        print(f"{metric}: {value}")

    print("\nMethod comparison:")
    for method, metrics in method_results.items():
        print(f"\n{method.upper()}")

        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
