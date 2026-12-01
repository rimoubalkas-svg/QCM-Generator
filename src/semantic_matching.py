
import re
import unicodedata
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(
        c for c in text if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", text.lower()).strip()


def numeric_value(text):
    text = normalize(text).replace(" ", "").replace(",", ".")

    if re.fullmatch(r"[+-]?\d+(\.\d+)?", text):
        return float(text)

    return None


class SemanticMatcher:
    def __init__(self):
        print("Loading multilingual embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)

    def compare(self, answer1, answer2):
        first = normalize(answer1)
        second = normalize(answer2)

        if first == second:
            return 1.0
            
        # Exact normalized matches have already been handled above.
        # Do not use substring matching for arbitrary numeric answers.
        # Preserve numeric values with units when comparing answers.
        number_unit_pattern = r"^([+-]?[\d\s]+(?:[.,]\d+)?)\s*([a-zA-Z]+)$"

        match1 = re.fullmatch(number_unit_pattern, first)
        match2 = re.fullmatch(number_unit_pattern, second)

        if match1 and match2:
            value1 = float(match1.group(1).replace(" ", "").replace(",", "."))
            value2 = float(match2.group(1).replace(" ", "").replace(",", "."))

            unit1 = match1.group(2)
            unit2 = match2.group(2)

            if unit1 == unit2:
                return float(np.isclose(
                    value1, value2, rtol=0.0, atol=1e-6
                ))

            return 0.0

        n1 = numeric_value(answer1)
        n2 = numeric_value(answer2)

        # Do not use semantic embeddings to compare numeric answers.
        if n1 is not None or n2 is not None:
            if n1 is None or n2 is None:
                return 0.0
            return float(np.isclose(n1, n2, rtol=0.0, atol=1e-6))

        vectors = self.model.encode(
            [answer1, answer2],
            normalize_embeddings=True
        )

        similarity = float(np.dot(vectors[0], vectors[1]))
        return max(0.0, min(1.0, similarity))

