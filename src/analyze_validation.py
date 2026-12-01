
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "validated_qcms.json"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    reasons = Counter()

    for index, qcm in enumerate(qcms, start=1):
        validation = qcm["validation"]

        print("\n" + "=" * 65)
        print(f"QCM {index}")
        print("=" * 65)

        print("Question:", qcm["question"])
        print("Expected answer:",
              qcm["options"][qcm["correct_answer"]])

        print("QA predicted:",
              validation.get("qa_answer", "N/A"))

        print("Confidence:",
              validation.get("qa_confidence", "N/A"))

        print("Accepted:",
              validation["accepted"])

        if not validation["accepted"]:
            if not validation.get("answer_match", False):
                reasons["Answer mismatch"] += 1

            if not validation.get("unique_options", False):
                reasons["Duplicate options"] += 1

            if not validation.get("no_distractor_match", False):
                reasons["Distractor conflict"] += 1

            if validation.get("qa_confidence", 0) < 0.10:
                reasons["Low QA confidence"] += 1

            if "error" in validation:
                reasons["Validation error"] += 1

    print("\n===== REJECTION REASONS =====")

    for reason, count in reasons.most_common():
        print(f"{reason}: {count}")

    print("\nNote: One QCM may have multiple rejection reasons.")


if __name__ == "__main__":
    main()
