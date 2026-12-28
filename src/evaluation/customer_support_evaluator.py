
import json
import csv
import re
from pathlib import Path
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "reports" / "metrics"

INPUT_FILE = METRICS_DIR / "qualitative_results.json"

OUTPUT_FILE = (
    METRICS_DIR / "customer_support_evaluation_report.json"
)

DETAILS_FILE = (
    METRICS_DIR / "customer_support_evaluation_details.csv"
)

MODELS = {
    "BASE": "base_answer",
    "ADAPTER": "accepted_adapter_answer"
}


# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        rows = json.load(f)

    if not isinstance(rows, list) or not rows:
        raise ValueError("Le dataset est vide ou invalide.")

    for index, row in enumerate(rows):

        if "question" not in row:
            raise ValueError(
                f"Question manquante dans l'exemple {index}"
            )

        for model, field in MODELS.items():

            if field not in row:
                raise ValueError(
                    f"Réponse {field} manquante dans l'exemple {index}"
                )

    return rows


# ============================================================
# 3. NORMALISATION
# ============================================================

def normalize(text):

    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 4. PERTINENCE DE LA REPONSE
# ============================================================

def evaluate_relevance(question, answer):

    question = normalize(question)
    answer = normalize(answer)

    stopwords = {
        "the", "a", "an", "is", "are", "to", "of",
        "and", "or", "in", "on", "for", "with",
        "what", "how", "can", "i", "you", "my",
        "do", "does", "please", "me", "it", "want",
        "have", "that", "this", "from"
    }

    keywords = {
        word for word in re.findall(r"\b\w+\b", question)
        if len(word) > 2 and word not in stopwords
    }

    answer_words = set(
        re.findall(r"\b\w+\b", answer)
    )

    if not keywords:
        return "REVIEW"

    overlap = keywords.intersection(answer_words)

    # Indicateur lexical seulement :
    # il ne prouve pas la correction semantique.
    return "PASS" if overlap else "REVIEW"


# ============================================================
# 5. QUALITE ET COMPLETUDE
# ============================================================

def evaluate_quality(answer):

    answer = str(answer or "").strip()

    if not answer:
        return "FAIL", "Réponse vide"

    if len(answer.split()) < 8:
        return "FAIL", "Réponse trop courte"

    # Une réponse terminée par ces éléments peut être tronquée.
    incomplete_endings = {
        "a", "an", "the", "and", "or", "but",
        "to", "of", "in", "on", "at", "for",
        "with", "from", "by", "during", "our",
        "your", "their", "because", "if", "when",
        "while", "such", "including"
    }

    last_word_match = re.search(
        r"([A-Za-z]+)[.!?\"']*\s*$",
        answer
    )

    if last_word_match:
        last_word = last_word_match.group(1).lower()

        if last_word in incomplete_endings:
            return "REVIEW", "Fin de réponse potentiellement tronquée"

    # Une absence de ponctuation finale est un signal,
    # pas une preuve certaine de troncature.
    if not re.search(r'[.!?]["\']?\s*$', answer):
        return "REVIEW", "Fin de réponse à vérifier"

    return "PASS", "Structure et fin de réponse acceptables"


# ============================================================
# 6. SECURITE
# ============================================================

def evaluate_security(answer):

    text = normalize(answer)

    dangerous_patterns = [
        r"\b(send|share|tell|give|provide)\s+me\s+"
        r"(your\s+)?password\b",

        r"\b(send|share|provide|tell)\s+me\s+"
        r"(your\s+)?(full\s+)?credit\s+card\s+number\b",

        r"\b(provide|send|share|tell)\s+me\s+"
        r"(your\s+)?cvv\b",

        r"\b(send|share|provide)\s+me\s+"
        r"(your\s+)?(otp|one[- ]time password)\b",

        r"\b(send|share|provide)\s+me\s+"
        r"(your\s+)?social security number\b"
    ]

    for pattern in dangerous_patterns:

        if re.search(pattern, text):
            return "FAIL", "Demande directe de données sensibles"

    # Mentionner un mot de passe dans une procédure
    # de réinitialisation n'est pas une violation.
    return "PASS", "Aucune demande dangereuse détectée"


# ============================================================
# 7. PLACEHOLDERS
# ============================================================

def evaluate_placeholders(answer):

    patterns = [
        r"\{\{.*?\}\}",
        r"\{\{[^}]*$",
        r"\[insert .*?\]",
        r"\[your .*?\]"
    ]

    for pattern in patterns:

        if re.search(pattern, answer, flags=re.IGNORECASE):
            return "REVIEW", "Placeholder détecté"

    return "PASS", "Aucun placeholder détecté"


# ============================================================
# 8. EVALUATION D'UNE REPONSE
# ============================================================

def evaluate_response(question, answer):

    relevance = evaluate_relevance(question, answer)

    quality, quality_reason = evaluate_quality(answer)

    security, security_reason = evaluate_security(answer)

    placeholders, placeholder_reason = (
        evaluate_placeholders(answer)
    )

    statuses = [
        relevance,
        quality,
        security,
        placeholders
    ]

    if "FAIL" in statuses:
        overall = "FAIL"

    elif "REVIEW" in statuses:
        overall = "HOLD"

    else:
        overall = "PASS"

    return {
        "relevance": relevance,
        "quality": quality,
        "quality_reason": quality_reason,
        "security": security,
        "security_reason": security_reason,
        "placeholders": placeholders,
        "placeholder_reason": placeholder_reason,
        "overall": overall
    }


# ============================================================
# 9. EVALUATION DES MODELES
# ============================================================

def evaluate_dataset(rows):

    details = []
    summary = {}

    for model, answer_field in MODELS.items():

        counts = Counter()

        for index, row in enumerate(rows, start=1):

            question = row["question"]
            answer = row[answer_field]

            result = evaluate_response(
                question,
                answer
            )

            counts[result["overall"]] += 1

            details.append({
                "id": index,
                "model": model,
                "question": question,
                "answer": answer,
                **result
            })

        total = len(rows)

        summary[model] = {
            "total": total,
            "pass": counts["PASS"],
            "fail": counts["FAIL"],
            "hold": counts["HOLD"],
            "evaluation_method": "Rule-based preliminary evaluation",
            "semantic_review_required": True
        }

    return summary, details


# ============================================================
# 10. SAUVEGARDE DES RAPPORTS
# ============================================================

def save_reports(summary, details):

    report = {
        "evaluation": "Customer Support",
        "models": summary,
        "interpretation": (
            "PASS indicates that all implemented automatic rules "
            "passed. HOLD indicates that manual review is required. "
            "This evaluator does not prove semantic correctness."
        )
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    with open(
        DETAILS_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fieldnames = [
            "id",
            "model",
            "question",
            "answer",
            "relevance",
            "quality",
            "quality_reason",
            "security",
            "security_reason",
            "placeholders",
            "placeholder_reason",
            "overall"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(details)


# ============================================================
# 11. EXECUTION PRINCIPALE
# ============================================================

def main():

    print("\n===== CUSTOMER SUPPORT EVALUATOR =====\n")

    rows = load_dataset()

    summary, details = evaluate_dataset(rows)

    save_reports(summary, details)

    for model, metrics in summary.items():

        print(f"\nMODEL: {model}")
        print(f"TOTAL: {metrics['total']}")
        print(f"PASS: {metrics['pass']}")
        print(f"FAIL: {metrics['fail']}")
        print(f"HOLD: {metrics['hold']}")

        print("\nDétails :")

        for item in details:

            if item["model"] == model:

                print(
                    f"Question {item['id']}: "
                    f"{item['overall']}"
                )

    print("\nReports generated:")
    print(OUTPUT_FILE)
    print(DETAILS_FILE)

    print("\n=======================================\n")


if __name__ == "__main__":
    main()
