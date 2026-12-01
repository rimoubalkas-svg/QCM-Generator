
import json
import random
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "results" / "experiment_passages.json"
OUTPUT_FILE = BASE_DIR / "results" / "baseline_qcms.json"

RANDOM_SEED = 42

# Patterns for identifying definitions in French course material.
DEFINITION_PATTERNS = [
    re.compile(
        r"^(.{3,75}?)\s+(?:est|désigne|représente|correspond à)\s+(.{15,250})$",
        re.IGNORECASE
    ),
    re.compile(
        r"^(.{3,60}?)\s*:\s*(.{20,250})$",
        re.IGNORECASE
    )
]


def clean(text):
    return re.sub(r"\s+", " ", text).strip(" .;:-")


def valid_term(term):
    words = term.split()

    return (
        1 <= len(words) <= 7
        and 3 <= len(term) <= 60
        and not re.search(r"\d{3,}", term)
        and "?" not in term
    )


def extract_definitions(text):
    definitions = []

    for line in text.splitlines():
        line = clean(line)

        if len(line) < 25:
            continue

        for pattern in DEFINITION_PATTERNS:
            match = pattern.match(line)

            if not match:
                continue

            term = clean(match.group(1))
            definition = clean(match.group(2))

            if not valid_term(term):
                continue

            if len(definition.split()) < 5:
                continue

            if term.lower() == definition.lower():
                continue

            definitions.append({
                "term": term,
                "definition": definition
            })

            break

    return definitions


def normalize(text):
    return clean(text).casefold()


def build_qcm(definition, vocabulary, rng):
    correct = definition["term"]

    candidates = [
        term for term in vocabulary
        if normalize(term) != normalize(correct)
        and normalize(term) not in normalize(definition["definition"])
        and normalize(correct) not in normalize(term)
        and normalize(term) not in normalize(correct)
    ]

    candidates = list({
        normalize(term): term for term in candidates
    }.values())

    if len(candidates) < 3:
        return None

    distractors = rng.sample(sorted(candidates), 3)

    answers = [correct] + distractors
    rng.shuffle(answers)

    letters = ["A", "B", "C", "D"]

    options = dict(zip(letters, answers))

    correct_letter = letters[answers.index(correct)]

    return {
        "question": (
            "Quel concept correspond à la définition suivante : "
            f"« {definition['definition']} » ?"
        ),
        "options": options,
        "correct_answer": correct_letter,
        "explanation": (
            f"Le passage associe « {correct} » "
            f"à cette définition."
        )
    }


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        passages = json.load(file)

    rng = random.Random(RANDOM_SEED)

    extracted = {}

    for passage in passages:
        extracted[passage["passage_id"]] = extract_definitions(
            passage["text"]
        )

    vocabulary = sorted({
        item["term"]
        for definitions in extracted.values()
        for item in definitions
    })

    print("===== RULE-BASED BASELINE =====")
    print("Passages:", len(passages))
    print("Extracted vocabulary:", len(vocabulary))

    results = []
    skipped = []

    for passage in passages:
        passage_id = passage["passage_id"]
        definitions = extracted[passage_id]

        if not definitions:
            skipped.append(passage_id)
            print(f"[SKIP] {passage_id}: no definition found")
            continue

        definition = rng.choice(definitions)

        qcm = build_qcm(definition, vocabulary, rng)

        if qcm is None:
            skipped.append(passage_id)
            print(f"[SKIP] {passage_id}: insufficient distractors")
            continue

        qcm.update({
            "passage_id": passage_id,
            "chunk_id": passage["chunk_id"],
            "method": "rule_based",
            "source": passage["source"],
            "page": passage["page"],
            "source_text": passage["text"]
        })

        results.append(qcm)

        print(f"[OK] {passage_id}: {qcm['question']}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== BASELINE RESULTS =====")
    print("Input passages:", len(passages))
    print("Generated QCMs:", len(results))
    print("Skipped:", len(skipped))
    print(
        "Coverage:",
        round(len(results) / len(passages) * 100, 2),
        "%"
    )
    print("Saved to:", OUTPUT_FILE)

    print(
        "\nWARNING: Distractors are automatically sampled "
        "and are not guaranteed to be incorrect."
    )


if __name__ == "__main__":
    main()

