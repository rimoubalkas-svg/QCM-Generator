
import csv
import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = RESULTS_DIR / "experiment_qcms.json"
OUTPUT_DIR = RESULTS_DIR / "human_review"

SEED = 42

FIELDS = [
    "qcm_id",
    "source",
    "page",
    "question",
    "option_A",
    "option_B",
    "option_C",
    "option_D",
    "proposed_answer",
    "source_text",
    "clarity_1_5",
    "difficulty_1_5",
    "unique_correct_0_1",
    "factually_correct_0_1",
    "self_contained_0_1",
    "comments"
]


def save_csv(path, rows):
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. "
            "Existing evaluations will not be overwritten."
        )

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    if len(qcms) != 60:
        raise ValueError(
            f"Expected 60 QCMs, found {len(qcms)}"
        )

    keys = [
        (q["passage_id"], q["method"])
        for q in qcms
    ]

    if len(set(keys)) != 60:
        raise ValueError("Duplicate experimental QCM keys")

    rng = random.Random(SEED)
    order = list(range(len(qcms)))
    rng.shuffle(order)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    mapping = []

    for position, index in enumerate(order, start=1):
        qcm = qcms[index]
        qcm_id = f"Q{position:03d}"

        rows.append({
            "qcm_id": qcm_id,
            "source": qcm["source"],
            "page": qcm["page"],
            "question": qcm["question"],
            "option_A": qcm["options"]["A"],
            "option_B": qcm["options"]["B"],
            "option_C": qcm["options"]["C"],
            "option_D": qcm["options"]["D"],
            "proposed_answer": qcm["correct_answer"],
            "source_text": qcm["source_text"],
            "clarity_1_5": "",
            "difficulty_1_5": "",
            "unique_correct_0_1": "",
            "factually_correct_0_1": "",
            "self_contained_0_1": "",
            "comments": ""
        })

        mapping.append({
            "qcm_id": qcm_id,
            "passage_id": qcm["passage_id"],
            "method": qcm["method"]
        })

    for evaluator in ["evaluator_1", "evaluator_2"]:
        path = OUTPUT_DIR / f"{evaluator}.csv"
        save_csv(path, rows)
        print("[OK]", path.name)

    mapping_path = OUTPUT_DIR / "method_mapping.json"

    if mapping_path.exists():
        raise FileExistsError(
            "Method mapping already exists. "
            "Review the existing files before regenerating."
        )

    with open(mapping_path, "w", encoding="utf-8") as file:
        json.dump(
            mapping,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== HUMAN EVALUATION READY =====")
    print("Questions:", len(rows))
    print("Evaluators:", 2)
    print("Ratings required:", len(rows) * 2)
    print("Folder:", OUTPUT_DIR)
    print("Method labels: hidden from evaluators")


if __name__ == "__main__":
    main()
