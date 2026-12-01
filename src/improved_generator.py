
import json
import random
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
OUTPUT_FILE = BASE_DIR / "results" / "improved_qcms.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:3b"

NUMBER_OF_QUESTIONS = 10


def generate_improved_qcm(text):
    prompt = f"""
Tu es un professeur universitaire spécialisé en création de QCM.

Génère exactement un QCM en français à partir du passage fourni.

EXIGENCES :

1. La question doit être autonome.
   Un étudiant doit pouvoir y répondre sans consulter le cours.

2. Pour une question de calcul, donne toutes les valeurs nécessaires.
   Exemple général : préciser les dimensions, unités et paramètres.

3. Pour une question théorique, utilise une formulation précise
   qui ne dépend pas d'un titre ou d'une diapositive.

4. Ne pose pas de questions sur :
   - les numéros de chapitres ;
   - le nom du professeur ;
   - les références implicites à un TP ;
   - les éléments non décrits dans la question.

5. Donne exactement quatre options A, B, C et D.

6. Une seule option doit être correcte.

7. Les trois distracteurs doivent être plausibles mais incorrects.

8. Les options doivent être distinctes.

9. La bonne réponse doit être soutenue par le passage.

10. Vérifie mentalement la question et les quatre réponses
    avant de retourner le résultat.

Retourne uniquement ce JSON :

{{
  "question": "Question claire et autonome",
  "options": {{
    "A": "Proposition A",
    "B": "Proposition B",
    "C": "Proposition C",
    "D": "Proposition D"
  }},
  "correct_answer": "A",
  "explanation": "Justification précise"
}}

PASSAGE :
{text}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "num_predict": 800
            }
        },
        timeout=180
    )

    response.raise_for_status()

    qcm = json.loads(response.json()["response"])

    if not isinstance(qcm, dict):
        raise ValueError("Invalid QCM JSON")

    required = [
        "question",
        "options",
        "correct_answer",
        "explanation"
    ]

    if any(key not in qcm for key in required):
        raise ValueError("Missing QCM fields")

    if not isinstance(qcm["options"], dict):
        raise ValueError("Options must be a dictionary")

    if set(qcm["options"]) != {"A", "B", "C", "D"}:
        raise ValueError("Exactly four options are required")

    if qcm["correct_answer"] not in qcm["options"]:
        raise ValueError("Invalid correct answer")

    if not isinstance(qcm["question"], str) or not qcm["question"].strip():
        raise ValueError("Empty question")

    if any(
        not isinstance(value, str) or not value.strip()
        for value in qcm["options"].values()
    ):
        raise ValueError("Empty option")

    return qcm


def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    candidates = [
        chunk for chunk in chunks
        if len(chunk["text"].split()) >= 80
    ]

    random.seed(42)
    selected = random.sample(
        candidates,
        min(NUMBER_OF_QUESTIONS, len(candidates))
    )

    results = []

    for index, chunk in enumerate(selected, start=1):
        print(f"\nGenerating improved QCM {index}/{len(selected)}")

        try:
            qcm = generate_improved_qcm(chunk["text"])

            qcm["source"] = chunk["source"]
            qcm["page"] = chunk["page"]
            qcm["chunk_id"] = chunk["chunk_id"]
            qcm["source_text"] = chunk["text"]

            results.append(qcm)

            print("[OK] Improved QCM generated")

        except Exception as error:
            print("[ERROR]", error)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("\n===== IMPROVED GENERATION RESULTS =====")
    print("Generated:", len(results))
    print("Requested:", NUMBER_OF_QUESTIONS)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
