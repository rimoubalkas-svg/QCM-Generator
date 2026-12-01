
from pathlib import Path
import nbformat as nbf

BASE = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = BASE / "notebooks"
OUTPUT = NOTEBOOK_DIR / "projet_11_qcm.ipynb"

nb = nbf.v4.new_notebook()

cells = []


def md(content):
    cells.append(nbf.v4.new_markdown_cell(content))


def code(content):
    cells.append(nbf.v4.new_code_cell(content))


md("""
# Projet 11 — Génération de QCM avec validation automatique

**Traitement Automatique du Langage Naturel — EMSI Rabat**

## Objectif

Développer un système de génération de questions à choix multiples
à partir de supports de cours, puis évaluer leur qualité grâce à
une validation automatique par modèle de questions-réponses.

### Approches comparées
1. Baseline déterministe par extraction de définitions
2. Génération avec Qwen2.5:3b — prompt initial
3. Génération avec Qwen2.5:3b — prompt amélioré

Le notebook analyse les résultats sauvegardés des expériences.
La génération et l'inférence ont été exécutées séparément avec
les modules Python du projet.
""")

md("""
## 1. Environnement et reproductibilité

Les données proviennent de cinq supports de cours.
Les passages sont sélectionnés avec une graine aléatoire fixée à 42.

Les fichiers JSON conservent la provenance des passages,
les questions générées, les réponses et les décisions du validateur.

Ce notebook doit être exécuté depuis le dossier du projet.
""")

code("""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path.cwd()

if not (BASE / "results" / "scientific_report.json").exists():
    BASE = Path.cwd().parent

RESULTS = BASE / "results"

assert (RESULTS / "scientific_report.json").exists(), (
    "Run this notebook from D:/QCM-Generator "
    "or its notebooks directory."
)

print("Python:", sys.version.split()[0])
print("Project:", BASE)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
""")

md("""
## 2. Données et constitution du corpus

Cinq documents PDF constituent le corpus.

Les documents ont été extraits avec PyMuPDF et divisés
en passages. Trente passages ont été sélectionnés pour
l'expérimentation.

Les données sont associées aux fichiers et aux pages d'origine.
""")

code("""
with open(
    RESULTS / "experiment_passages.json",
    encoding="utf-8"
) as f:
    passages = json.load(f)

df_passages = pd.DataFrame(passages)

print("Nombre de passages:", len(df_passages))
print("Nombre de sources:", df_passages["source"].nunique())

display(
    df_passages.groupby("source")
    .size()
    .rename("passages")
    .reset_index()
)

assert len(df_passages) == 30
assert df_passages["source"].nunique() == 5
""")

md("""
## 3. Méthodes de génération

### Baseline

La méthode déterministe recherche des définitions
à l'aide d'expressions régulières et construit des
distracteurs à partir d'un vocabulaire extrait.

### Génération avancée

Qwen2.5:3b génère les questions et quatre propositions.
Deux stratégies de prompting ont été expérimentées
sur les mêmes trente passages.

Le prompt amélioré demande explicitement des questions
autonomes, des données de calcul complètes et des
distracteurs distincts.

**Limite :** les deux méthodes LLM utilisent le même modèle.
La comparaison porte donc sur le prompt, pas sur deux
architectures de modèles différentes.
""")

code("""
with open(
    RESULTS / "experiment_qcms.json",
    encoding="utf-8"
) as f:
    generated = json.load(f)

with open(
    RESULTS / "baseline_qcms.json",
    encoding="utf-8"
) as f:
    baseline = json.load(f)

df_generated = pd.DataFrame(generated)

display(
    df_generated.groupby("method")
    .agg(
        questions=("question", "count"),
        mean_generation_seconds=(
            "generation_seconds", "mean"
        )
    )
    .reset_index()
)

print("Baseline QCMs:", len(baseline))
print(
    "Baseline coverage:",
    round(len(baseline) / len(passages) * 100, 2),
    "%"
)

assert len(generated) == 60
""")

md("""
## 4. Validation automatique

Le validateur combine :

- un modèle QA extractif multilingue ;
- une comparaison sémantique des réponses ;
- un traitement spécifique des valeurs numériques ;
- une vérification des options distinctes ;
- un seuil de confiance.

Les scores de similarité et de confiance sont des
heuristiques, et non des preuves de correction factuelle.

Le système inclut également un contrôle qualitatif
par LLM, testé séparément sur des questions pilotes.
""")

code("""
with open(
    RESULTS / "scientific_report.json",
    encoding="utf-8"
) as f:
    report = json.load(f)

full = pd.DataFrame.from_dict(
    report["full_llm_comparison"],
    orient="index"
)

display(full)

assert full["total"].sum() == 60
""")

md("""
## 5. Comparaison des générations LLM

Les deux approches ont généré 30 QCM chacune,
à partir des mêmes passages.

On mesure ici le taux de rejet du filtre automatique.

**Attention :** ce taux ne mesure pas directement
la qualité pédagogique ni la précision factuelle.
""")

code("""
fig, ax = plt.subplots(figsize=(8, 4))

full["rejection_rate"].plot.bar(ax=ax)

ax.set_title("Taux de rejet par méthode LLM")
ax.set_ylabel("Rejet (%)")
ax.set_xlabel("Méthode")
ax.set_ylim(0, 105)
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()
""")

md("""
## 6. Comparaison sur les passages communs

La méthode rule-based ne génère pas de question
pour tous les passages.

La comparaison à trois méthodes est donc limitée
aux passages où une question baseline existe.

Cette analyse conditionnelle ne remplace pas
la mesure de couverture sur les 30 passages.
""")

code("""
shared = pd.DataFrame.from_dict(
    report["shared_comparison"],
    orient="index"
)

display(shared)

ax = shared["acceptance_rate"].plot.bar(figsize=(8, 4))
ax.set_title("Acceptation QA sur les passages communs")
ax.set_ylabel("Acceptation (%)")
ax.set_xlabel("Méthode")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()
""")

md("""
## 7. Étude d'ablation

Nous évaluons différentes configurations du filtre :

- filtre complet ;
- sans seuil de confiance ;
- sans contrôle des distracteurs ;
- avec un seuil de confiance réduit.

Les décisions sont recalculées à partir des sorties QA
préalablement sauvegardées.
""")

code("""
ablation = pd.DataFrame(report["ablation_results"])

pivot = ablation.pivot(
    index="configuration",
    columns="method",
    values="rejection_rate"
)

display(pivot)

ax = pivot.plot.bar(figsize=(10, 5))
ax.set_title("Étude d'ablation du validateur")
ax.set_ylabel("Taux de rejet (%)")
ax.set_ylim(0, 105)
ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()
""")

md("""
## 8. Analyse des erreurs

Les rejets peuvent provenir :

1. d'une erreur dans la question générée ;
2. d'une réponse QA extraite incorrectement ;
3. d'un échec de correspondance entre deux formulations ;
4. d'un distracteur ambigu ou incorrect ;
5. d'une information nécessaire absente de la question.

Ces catégories nécessitent une vérification humaine
du passage source.
""")

code("""
diagnostics = pd.read_csv(
    RESULTS / "validation_diagnostics.csv",
    sep=";",
    encoding="utf-8-sig"
)

display(
    diagnostics[
        [
            "passage_id",
            "method",
            "question",
            "qa_answer",
            "failed_checks"
        ]
    ].head(12)
)

print("Total diagnostic records:", len(diagnostics))
""")

md("""
## 9. Évaluation humaine

Le protocole prévoit :

- 60 QCM ;
- deux évaluateurs indépendants ;
- clarté et difficulté sur une échelle de 1 à 5 ;
- unicité, correction factuelle et autonomie sur 0 ou 1 ;
- accord inter-évaluateurs par kappa de Cohen.

Les résultats humains ne doivent pas être inventés.
Ils sont présentés uniquement lorsque les fichiers
d'annotation sont entièrement remplis.
""")

code("""
human_file = (
    RESULTS / "human_review" /
    "human_evaluation_results.json"
)

if human_file.exists():
    with open(human_file, encoding="utf-8") as f:
        human_results = json.load(f)

    print("Human evaluation completed.")
    print(
        json.dumps(
            human_results,
            ensure_ascii=False,
            indent=2
        )
    )
else:
    print(
        "Human evaluation: PENDING. "
        "No human metrics are reported."
    )
""")

md("""
## 10. Limites et considérations éthiques

- Les filtres peuvent rejeter des questions correctes.
- Un modèle QA n'est pas un vérificateur factuel parfait.
- Les distracteurs peuvent être ambigus.
- Le corpus est limité à cinq supports de cours.
- La baseline n'offre qu'une couverture partielle.
- Les notes humaines et l'accord entre évaluateurs
  restent indispensables.
- Les supports pédagogiques doivent être utilisés avec
  l'autorisation appropriée et leur provenance documentée.

## Conclusion

Le projet démontre une chaîne de génération de QCM,
de validation automatique et d'évaluation expérimentale.

Les résultats montrent les limites des comparaisons
fondées uniquement sur le taux de rejet.

La qualité finale doit être établie par l'évaluation humaine.
""")

md("""
## Références et logiciels

- Supports de cours utilisés pour le corpus :
  titres et provenance documentés dans les fichiers sources.
- Qwen2.5 — modèle de génération utilisé via Ollama.
- Transformers — modèle QA extractif.
- Sentence Transformers — similarité sémantique.
- PyMuPDF — extraction des documents.
- scikit-learn — métriques d'évaluation.

Les versions précises des dépendances sont conservées
dans `requirements.txt`.
""")

nb["cells"] = cells

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python"
    }
}

NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUTPUT)

print("Notebook created:", OUTPUT)
print("Number of cells:", len(cells))
