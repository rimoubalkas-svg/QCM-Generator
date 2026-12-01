
import json
import re
import unicodedata
from pathlib import Path
from src.semantic_matching import SemanticMatcher
import torch
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "generated_qcms.json"
OUTPUT_FILE = BASE_DIR / "results" / "validated_qcms.json"

MODEL_NAME = "deepset/xlm-roberta-base-squad2"


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(
        c for c in text if not unicodedata.combining(c)
    )
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return text


def build_validator():
    print("Loading QA validation model...")

    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "question-answering",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device
    )



def validate_qcm(qcm, qa_model, matcher):
    question = qcm["question"]
    context = qcm["source_text"]
    options = qcm["options"]
    correct_letter = qcm["correct_answer"]

    result = qa_model(
        question=question,
        context=context
    )

    predicted_answer = result["answer"].strip()
    confidence = float(result["score"])

    similarities = {
        letter: matcher.compare(predicted_answer, answer)
        for letter, answer in options.items()
    }

    best_letter = max(similarities, key=similarities.get)
    best_similarity = similarities[best_letter]

    correct_similarity = similarities[correct_letter]

    unique_options = len({
        normalize(value) for value in options.values()
    }) == 4

    # Preliminary thresholds for experimentation.
    similarity_threshold = 0.75
    confidence_threshold = 0.10

    answer_match = (
        correct_similarity >= similarity_threshold
        and best_letter == correct_letter
    )

    no_distractor_match = all(
        score < similarity_threshold
        for letter, score in similarities.items()
        if letter != correct_letter
    )

    accepted = (
        confidence >= confidence_threshold
        and answer_match
        and unique_options
        and no_distractor_match
    )

    return {
        **qcm,
        "validation": {
            "qa_answer": predicted_answer,
            "qa_confidence": round(confidence, 4),
            "similarities": {
                letter: round(score, 4)
                for letter, score in similarities.items()
            },
            "best_option": best_letter,
            "answer_match": answer_match,
            "unique_options": unique_options,
            "no_distractor_match": no_distractor_match,
            "accepted": accepted
        }
    }



def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        qcms = json.load(file)

    qa_model = build_validator()
    matcher = SemanticMatcher()
    validated = []

    for index, qcm in enumerate(qcms, start=1):
        print(f"\nValidating QCM {index}/{len(qcms)}")

        try:
            result = validate_qcm(qcm, qa_model, matcher)
            validated.append(result)

            status = (
                "ACCEPTED"
                if result["validation"]["accepted"]
                else "REJECTED"
            )

            print("QA answer:", result["validation"]["qa_answer"])
            print("Status:", status)

        except Exception as error:
            print("Validation error:", error)
            validated.append({
                **qcm,
                "validation": {
                    "accepted": False,
                    "error": str(error)
                }
            })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(validated, file, ensure_ascii=False, indent=2)

    accepted = sum(
        item["validation"]["accepted"]
        for item in validated
    )

    rejected = len(validated) - accepted

    print("\n===== VALIDATION RESULTS =====")
    print("Total:", len(validated))
    print("Accepted:", accepted)
    print("Rejected:", rejected)

    if validated:
        print(
            "Rejection rate:",
            round(rejected / len(validated) * 100, 2),
            "%"
        )

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
