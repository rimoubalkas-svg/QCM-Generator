
import json
import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:3b"


def check_question_quality(qcm):
    """
    Evaluate QCM clarity, completeness and answer uniqueness.

    The LLM acts as a preliminary quality judge.
    Its decisions must later be evaluated against human labels.
    """

    question = qcm["question"]
    options = qcm["options"]
    correct_answer = qcm["correct_answer"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question is missing or empty")

    if not isinstance(options, dict) or set(options) != {
        "A", "B", "C", "D"
    }:
        raise ValueError("Exactly four options A, B, C, D are required")

    if correct_answer not in options:
        raise ValueError("Invalid correct answer")

    prompt = f"""
Tu es un évaluateur impartial de QCM universitaires.

Ta mission est de déterminer si un QCM est clair, complet
et possède une seule bonne réponse.

Ne cherche pas systématiquement à accepter ou rejeter.
Base chaque décision sur les informations réellement présentes.

QUESTION :
{question}

OPTIONS :
{json.dumps(options, ensure_ascii=False)}

RÉPONSE ANNONCÉE :
{correct_answer}

RÈGLES D'ÉVALUATION :

1. CLARTÉ
- Vérifie que la question est compréhensible.
- Une question théorique peut utiliser les connaissances
  générales du domaine.
- Rejette les références à un chapitre, une diapositive
  ou un exercice non identifié.

2. COMPLÉTUDE
- Identifie les informations nécessaires pour répondre.
- Vérifie soigneusement lesquelles sont déjà présentes.
- Ne déclare jamais une information manquante si elle
  apparaît explicitement dans la question.
- Pour une question de calcul, vérifie que toutes les
  valeurs nécessaires sont données.
- Ne suppose pas de valeurs numériques absentes.
- Ne demande pas que la question fournisse elle-même
  son résultat : le résultat doit être calculé par l'étudiant.

3. UNICITÉ DE LA RÉPONSE
- Examine indépendamment les quatre options.
- Vérifie qu'une seule option est correcte.
- Ne considère pas la réponse annoncée comme une preuve.
- Si deux options sont correctes, rejette le QCM.

4. DISTRACTEURS
- Les trois mauvaises réponses doivent être distinctes.
- Elles doivent être plausibles mais incorrectes.
- Ne rejette pas une option uniquement parce qu'elle
  ressemble sémantiquement à la bonne réponse.

5. JUSTIFICATION
- Justifie précisément chaque problème identifié.
- Si une information manque, indique laquelle.
- N'invente pas de problème qui n'existe pas.
- Si aucune information ne manque, retourne une liste vide.

Retourne uniquement un objet JSON valide contenant :

- "clear" : booléen
- "self_contained" : booléen
- "single_correct_answer" : booléen
- "distractors_valid" : booléen
- "missing_information" : liste de chaînes
- "reason" : justification courte en français

Utilise true ou false selon ton analyse réelle.
Ne retourne aucun texte en dehors du JSON.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 500
            }
        },
        timeout=180
    )

    response.raise_for_status()

    raw_response = response.json().get("response", "")

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Ollama returned invalid JSON"
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Quality result must be a JSON object")

    required = [
        "clear",
        "self_contained",
        "single_correct_answer",
        "distractors_valid"
    ]

    for key in required:
        if type(result.get(key)) is not bool:
            raise ValueError(
                f"Invalid or missing boolean field: {key}"
            )

    missing = result.get("missing_information", [])

    if not isinstance(missing, list):
        raise ValueError(
            "missing_information must be a list"
        )

    if not all(isinstance(item, str) for item in missing):
        raise ValueError(
            "Every missing_information item must be a string"
        )

    reason = result.get("reason", "")

    if not isinstance(reason, str):
        raise ValueError("reason must be a string")

    result["missing_information"] = missing
    result["reason"] = reason

    result["quality_passed"] = all(
        result[key] for key in required
    )

    # Inconsistent results should fail safely.
    if missing and result["self_contained"]:
        result["self_contained"] = False
        result["quality_passed"] = False

    return result
