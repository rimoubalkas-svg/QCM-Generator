
import json
import random
import re
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
RESULTS_DIR = BASE_DIR / "results"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:3b"


def generate_qcm(text):
    """Generate one multiple-choice question from a course passage."""

    prompt = f"""
Tu es un enseignant universitaire.

Génère exactement UN QCM en français à partir du texte fourni.


Règles :
- La question doit être claire, précise et non ambiguë.
- La question doit être compréhensible sans avoir accès au cours.
- Toute donnée nécessaire à un calcul doit figurer dans la question.
- Ne pose pas de question sur une valeur numérique sans fournir
  les informations nécessaires pour la calculer.
- Donne exactement 4 choix : A, B, C, D.
- Une seule réponse doit être correcte.
- Les 3 distracteurs doivent être plausibles mais incorrects.
- Toutes les options doivent être différentes.
- La bonne réponse doit être explicitement soutenue par le texte.
- N'invente aucune information absente du texte.
- Évite les questions sur les numéros de pages ou les titres.
- Privilégie les questions de compréhension et d'application.


Retourne uniquement un objet JSON valide avec cette structure :
{{
  "question": "Question ici",
  "options": {{
    "A": "Réponse A",
    "B": "Réponse B",
    "C": "Réponse C",
    "D": "Réponse D"
  }},
  "correct_answer": "A",
  "explanation": "Justification de la bonne réponse"
}}

Texte du cours :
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
                "temperature": 0.3,
                "num_predict": 650
            }
        },
        timeout=180
    )

    response.raise_for_status()
    raw = response.json()["response"]

    try:
        qcm = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("The model did not return valid JSON")
        qcm = json.loads(match.group())

    if not isinstance(qcm, dict):
        raise ValueError("QCM must be a JSON object")

    required = ["question", "options", "correct_answer", "explanation"]

    if not all(key in qcm for key in required):
        raise ValueError("Missing required QCM fields")

    if not isinstance(qcm["options"], dict):
        raise ValueError("Options must be a dictionary")

    if set(qcm["options"].keys()) != {"A", "B", "C", "D"}:
        raise ValueError("QCM must contain options A, B, C, D")

    if qcm["correct_answer"] not in {"A", "B", "C", "D"}:
        raise ValueError("Invalid correct answer")

    if not isinstance(qcm["question"], str) or not qcm["question"].strip():
        raise ValueError("Empty question")

    if any(
        not isinstance(option, str) or not option.strip()
        for option in qcm["options"].values()
    ):
        raise ValueError("Empty option")

    return qcm


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Select a meaningful passage, not just a title slide.
    candidates = [
        chunk for chunk in chunks
        if len(chunk["text"].split()) >= 80
    ]

    if not candidates:
        raise ValueError("No sufficiently long course passages found")

    random.seed(42)
    selected = random.choice(candidates)

    print("Source:", selected["source"])
    print("Page:", selected["page"])
    print("Generating QCM...\n")

    qcm = generate_qcm(selected["text"])

    qcm["source"] = selected["source"]
    qcm["page"] = selected["page"]
    qcm["chunk_id"] = selected["chunk_id"]
    qcm["source_text"] = selected["text"]

    output_file = RESULTS_DIR / "first_qcm.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(qcm, file, ensure_ascii=False, indent=2)

    print(json.dumps(qcm, ensure_ascii=False, indent=2))
    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()
