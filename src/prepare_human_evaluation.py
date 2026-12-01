
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

DATASETS = [
    ("original", RESULTS_DIR / "generated_qcms.json"),
    ("improved", RESULTS_DIR / "improved_qcms.json"),
]

OUTPUT_FILE = RESULTS_DIR / "human_evaluation.csv"

FIELDNAMES = [
    "qcm_id",
    "method",
    "source",
    "page",
    "question",
    "option_A",
    "option_B",
    "option_C",
    "option_D",
    "correct_answer",
    "explanation",
    "clarity_1_5",
    "difficulty_1_5",
    "unique_correct_0_1",
    "factually_correct_0_1",
    "self_contained_0_1",
    "comments",
]


def main():
    rows = []
    qcm_id = 1

    for method, file_path in DATASETS:
        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with open(file_path, "r", encoding="utf-8") as file:
            qcms = json.load(file)

        for qcm in qcms:
            options = qcm["options"]

            rows.append({
                "qcm_id": qcm_id,
                "method": method,
                "source": qcm.get("source", ""),
                "page": qcm.get("page", ""),
                "question": qcm["question"],
                "option_A": options["A"],
                "option_B": options["B"],
                "option_C": options["C"],
                "option_D": options["D"],
                "correct_answer": qcm["correct_answer"],
                "explanation": qcm.get("explanation", ""),
                "clarity_1_5": "",
                "difficulty_1_5": "",
                "unique_correct_0_1": "",
                "factually_correct_0_1": "",
                "self_contained_0_1": "",
                "comments": "",
            })

            qcm_id += 1

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(rows)

    print("===== HUMAN EVALUATION DATASET =====")
    print("Total QCMs:", len(rows))
    print("Original:", sum(r["method"] == "original" for r in rows))
    print("Improved:", sum(r["method"] == "improved" for r in rows))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
