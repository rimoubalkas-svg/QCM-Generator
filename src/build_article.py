
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
OUTPUT = BASE / "results" / "article_draft.pdf"

# Draft placeholders. Final names will be added later.
AUTHORS = "Étudiant 1 - Étudiant 2"
SCHOOL = "EMSI Rabat"
YEAR = "2026-2027"

with open(
    RESULTS / "scientific_report.json",
    encoding="utf-8"
) as f:
    report = json.load(f)

full = report["full_llm_comparison"]
shared = report["shared_comparison"]

# Register a Unicode font for French accents.
font_paths = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]

font_path = next(
    (p for p in font_paths if p.exists()),
    None
)

if font_path is None:
    raise FileNotFoundError(
        "A Unicode TrueType font is required."
    )

pdfmetrics.registerFont(
    TTFont("ArticleFont", str(font_path))
)

NAVY = colors.HexColor("#17324D")
GRAY = colors.HexColor("#555F6B")
LIGHT = colors.HexColor("#EEF2F5")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ArticleTitle",
    fontName="ArticleFont",
    fontSize=16,
    leading=21,
    alignment=TA_CENTER,
    textColor=NAVY,
    spaceAfter=13
))

styles.add(ParagraphStyle(
    name="ArticleHeading",
    fontName="ArticleFont",
    fontSize=10.5,
    leading=14,
    textColor=NAVY,
    spaceBefore=12,
    spaceAfter=5,
    keepWithNext=True
))

styles.add(ParagraphStyle(
    name="ArticleBody",
    fontName="ArticleFont",
    fontSize=8.5,
    leading=12.7,
    alignment=TA_JUSTIFY,
    spaceAfter=7
))

styles.add(ParagraphStyle(
    name="ArticleCaption",
    fontName="ArticleFont",
    fontSize=7.5,
    leading=11,
    textColor=GRAY,
    alignment=TA_CENTER,
    spaceAfter=8
))

story = []


def paragraph(text):
    story.append(Paragraph(text, styles["ArticleBody"]))


def heading(text):
    story.append(Paragraph(text, styles["ArticleHeading"]))


def caption(text):
    story.append(Paragraph(text, styles["ArticleCaption"]))


def make_table(headers, rows, widths=None):
    data = [
        [Paragraph(escape(str(x)), styles["ArticleBody"])
         for x in headers]
    ]

    for row in rows:
        data.append([
            Paragraph(escape(str(x)), styles["ArticleBody"])
            for x in row
        ])

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="CENTER"
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
    ]))

    story.append(table)
    story.append(Spacer(1, 9))


def add_figure(filename, description):
    path = RESULTS / "figures" / filename

    if not path.exists():
        return

    img = Image(str(path))
    max_width = 440
    max_height = 215

    scale = min(
        max_width / img.imageWidth,
        max_height / img.imageHeight
    )

    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale

    story.append(KeepTogether([
        img,
        Paragraph(description, styles["ArticleCaption"])
    ]))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("ArticleFont", 7)
    canvas.setFillColor(GRAY)

    canvas.drawString(
        40, 28,
        "TALN - Projet 11 | EMSI Rabat"
    )

    canvas.drawRightString(
        A4[0] - 40, 28,
        f"Page {doc.page}"
    )

    canvas.restoreState()


story.append(Paragraph(
    "Génération automatique de QCM à partir de supports "
    "pédagogiques avec validation par questions-réponses",
    styles["ArticleTitle"]
))

caption(f"{AUTHORS} | {SCHOOL} | {YEAR}")

heading("Résumé")

paragraph(
    "Ce travail étudie la génération automatique de questions "
    "à choix multiples à partir de cinq supports pédagogiques. "
    "Une approche déterministe fondée sur l'extraction de "
    "définitions est comparée à deux stratégies de génération "
    "utilisant Qwen2.5:3b. Un validateur combine un modèle "
    "de questions-réponses extractif, une similarité sémantique, "
    "une comparaison numérique et des règles de filtrage. "
    "Les expériences portent sur 30 passages et 60 QCM "
    "générés par LLM. Les résultats montrent une forte "
    "sensibilité du taux de rejet aux limites de "
    "l'appariement des réponses. Les conclusions sur la qualité "
    "pédagogique restent provisoires en attente de deux "
    "évaluations humaines indépendantes."
)

paragraph(
    "<b>Mots-clés :</b> TALN, QCM, LLM, question-answering, "
    "validation automatique, évaluation."
)

heading("1. Introduction")

paragraph(
    "La création manuelle de QCM pédagogiques nécessite "
    "du temps et une expertise disciplinaire. "
    "Les modèles de langage facilitent cette tâche, "
    "mais peuvent produire des questions ambiguës, "
    "des réponses erronées ou des distracteurs invalides. "
    "L'objectif du projet est de construire une chaîne "
    "de génération et de validation traçable, puis "
    "d'étudier ses limites à l'aide d'expériences contrôlées."
)

heading("2. Corpus et préparation des données")

paragraph(
    "Le corpus comprend cinq supports de cours au format PDF, "
    "totalisant 242 pages contenant du texte. L'extraction "
    "est réalisée avec PyMuPDF, suivie d'une segmentation "
    "en 254 passages. Une sélection déterministe, "
    "avec graine aléatoire 42, fournit 30 passages "
    "issus des cinq documents. Les documents et leurs "
    "pages d'origine sont conservés pour la traçabilité."
)

make_table(
    ["Document", "Passages retenus"],
    [
        ["Chapitre 3", "4"],
        ["Chapitre 4", "7"],
        ["Cours TP LLM", "7"],
        ["Chapitre 1", "6"],
        ["Chapitre 2", "6"]
    ],
    [330, 140]
)

heading("3. Méthodologie")

paragraph(
    "<b>Baseline déterministe.</b> Des expressions régulières "
    "identifient des définitions dans les passages. "
    "Chaque définition devient une question et trois "
    "concepts extraits du vocabulaire servent de distracteurs. "
    "Cette méthode est simple et reproductible, "
    "mais produit parfois des définitions incomplètes."
)

paragraph(
    "<b>Génération par LLM.</b> Qwen2.5:3b est utilisé "
    "localement via Ollama. Le prompt initial demande "
    "une question, quatre réponses et une justification. "
    "Le prompt amélioré ajoute des règles d'autonomie "
    "de la question, de complétude des données et "
    "d'unicité de la bonne réponse. Les deux stratégies "
    "sont testées sur les mêmes 30 passages."
)

paragraph(
    "<b>Validation automatique.</b> Le validateur utilise "
    "un modèle QA extractif multilingue et compare sa "
    "réponse aux quatre propositions à l'aide d'un "
    "modèle d'embeddings multilingue. Les réponses numériques "
    "sont traitées séparément. Des règles contrôlent "
    "la confiance, la correspondance de la bonne réponse, "
    "les doublons et les conflits entre distracteurs. "
    "Ces critères restent heuristiques."
)

heading("4. Résultats expérimentaux")

make_table(
    ["Méthode", "QCM", "Acceptés", "Rejet (%)"],
    [
        [
            "Qwen initial",
            "30",
            str(full["original"]["accepted"]),
            str(full["original"]["rejection_rate"])
        ],
        [
            "Qwen amélioré",
            "30",
            str(full["improved"]["accepted"]),
            str(full["improved"]["rejection_rate"])
        ]
    ],
    [180, 75, 90, 125]
)

add_figure(
    "full_comparison.png",
    "Figure 1. Taux de rejet du validateur sur 60 QCM."
)

paragraph(
    "Le prompt amélioré présente un taux de rejet "
    "supérieur au prompt initial. Cette différence "
    "ne constitue pas une preuve de qualité inférieure, "
    "car le validateur peut commettre des faux rejets."
)

heading("5. Comparaison avec la baseline")

paragraph(
    f"La baseline génère {len(json.load(open(RESULTS / 'baseline_qcms.json', encoding='utf-8')))} "
    "QCM sur 30 passages, soit une couverture de 43,33 %. "
    "Une comparaison à trois méthodes est conduite sur "
    "les 13 passages pour lesquels la baseline produit une question."
)

make_table(
    ["Méthode", "Acceptés / 13", "Rejet (%)"],
    [
        [
            method,
            f"{metrics['accepted']}/13",
            str(metrics["rejection_rate"])
        ]
        for method, metrics in shared.items()
    ],
    [190, 125, 155]
)

heading("6. Étude d'ablation")

paragraph(
    "Quatre configurations du validateur sont étudiées : "
    "configuration complète, suppression du seuil de confiance, "
    "suppression du contrôle des distracteurs et réduction "
    "du seuil de confiance. Les décisions sont recalculées "
    "à partir des sorties QA sauvegardées."
)

make_table(
    ["Méthode", "Configuration", "Acceptés"],
    [
        [
            row["method"],
            row["configuration"].replace("_", " "),
            f"{row['accepted']}/{row['total']}"
        ]
        for row in report["ablation_results"]
    ],
    [110, 260, 100]
)

heading("7. Analyse des erreurs")

paragraph(
    "L'analyse diagnostique révèle que la règle "
    "de correspondance des réponses constitue le principal "
    "motif de rejet : 23 questions sur 30 pour le prompt "
    "initial et 27 sur 30 pour le prompt amélioré. "
    "Certaines réponses extraites sont des paraphrases "
    "partielles, tandis que d'autres correspondent "
    "à des titres ou passages non pertinents. "
    "Des questions ambiguës et des distracteurs invalides "
    "ont également été observés."
)

paragraph(
    "Par exemple, une question demandant le poids mémoire "
    "d'une image sans préciser le nombre de canaux "
    "peut être acceptée par le modèle QA alors qu'elle "
    "n'est pas entièrement autonome. Inversement, "
    "des réponses proches comme « Geler » et "
    "« Geler certaines couches » peuvent être "
    "rejetées par une comparaison trop stricte."
)

heading("8. Évaluation et limites")

paragraph(
    "Une grille comportant cinq critères a été préparée "
    "pour 60 questions : clarté, difficulté, unicité "
    "de la réponse, correction factuelle et autonomie. "
    "Des évaluations préliminaires assistées par IA existent, "
    "mais ne peuvent être présentées comme deux annotations "
    "humaines indépendantes. L'accord inter-évaluateurs "
    "reste donc à mesurer après une véritable double "
    "annotation."
)

paragraph(
    "Les principales limites concernent la taille du corpus, "
    "le faible nombre de questions baseline, "
    "l'absence de calibration du validateur sur des jugements "
    "humains indépendants et la possibilité d'erreurs "
    "factuelles dans les réponses générées. "
    "Les supports doivent être utilisés avec les "
    "autorisations appropriées, et aucune évaluation "
    "automatique ne doit remplacer totalement "
    "la vérification pédagogique humaine."
)

heading("9. Conclusion")

paragraph(
    "Le projet démontre une chaîne fonctionnelle "
    "d'extraction documentaire, de génération de QCM, "
    "de validation QA et d'analyse expérimentale. "
    "Les résultats soulignent qu'un taux de rejet élevé "
    "ne prouve pas nécessairement une mauvaise qualité "
    "des questions. Une annotation humaine indépendante "
    "est nécessaire pour mesurer la fiabilité du filtre "
    "et conclure sur l'intérêt réel du prompt amélioré."
)

heading("Références et outils")

paragraph(
    "[1] Supports pédagogiques utilisés, "
    "cinq fichiers PDF du corpus du projet.<br/>"
    "[2] Qwen2.5, modèle de langage utilisé via Ollama.<br/>"
    "[3] Transformers, modèle QA extractif multilingue.<br/>"
    "[4] Sentence Transformers, embeddings multilingues.<br/>"
    "[5] PyMuPDF, extraction de documents PDF.<br/>"
    "[6] scikit-learn, métriques d'évaluation."
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

doc = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=43,
    bottomMargin=45,
    title="Génération de QCM avec validation automatique",
    author=AUTHORS
)

doc.build(story, onFirstPage=footer, onLaterPages=footer)

import pymupdf

with pymupdf.open(OUTPUT) as pdf:
    pages = len(pdf)

print("===== ARTICLE GENERATED =====")
print("PDF:", OUTPUT)
print("Pages:", pages)

if pages > 7:
    print("WARNING: Article exceeds the 7-page limit.")
else:
    print("Page limit: OK")

print("Human evaluation: pending independent verification")
