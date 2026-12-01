
import json

from src.question_quality import check_question_quality


def main():
    valid_qcm = {
        "question": (
            "Une image RGB de 1920 × 1080 pixels possède "
            "3 canaux codés sur 8 bits chacun. "
            "Combien de bits sont nécessaires pour stocker "
            "cette image brute, sans compression ?"
        ),
        "options": {
            "A": "49 766 400 bits",
            "B": "16 588 800 bits",
            "C": "6 220 800 bits",
            "D": "2 073 600 bits"
        },
        "correct_answer": "A"
    }

    print("Testing a complete QCM...\n")

    result = check_question_quality(valid_qcm)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
