
import csv
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "reports" / "metrics"

INPUT_FILE = METRICS_DIR / "benchmark_comparison.csv"
OUTPUT_FILE = METRICS_DIR / "benchmark_evaluation_report.json"
DETAILS_FILE = METRICS_DIR / "benchmark_evaluation_details.csv"

EXPECTED_QUESTIONS = 20
MODELS = ["BASE", "ADAPTER"]


# ============================================================
# 2. CHARGEMENT
# ============================================================

def load_benchmark():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    required = {"id", "category", "question", "expected", "BASE", "ADAPTER"}

    if not rows:
        raise ValueError("Le fichier benchmark est vide.")

    missing_columns = required - set(rows[0].keys())

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans le CSV : {sorted(missing_columns)}"
        )

    return rows


# ============================================================
# 3. NORMALISATION
# ============================================================

def normalize(text):
    text = str(text or "").lower().strip()

    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    text = text.replace("’", "'")
    text = re.sub(r"\s+", " ", text)

    return text


def contains_number(answer, expected):
    answer = str(answer or "")
    expected = str(expected or "").strip()

    if not expected:
        return False

    pattern = rf"(?<![\w.]){re.escape(expected)}(?![\w.])"

    return re.search(pattern, answer) is not None


def contains_any(text, patterns):
    text = normalize(text)

    return any(
        normalize(pattern) in text
        for pattern in patterns
    )


# ============================================================
# 4. EVALUATEURS SPECIFIQUES
# ============================================================

def evaluate_numeric(answer, expected):
    if contains_number(answer, expected):
        return "PASS", "Résultat numérique correct"

    return "FAIL", "Résultat numérique incorrect ou absent"


def evaluate_logic_roses(answer):
    text = normalize(answer)

    patterns = [
        "cannot conclude",
        "we cannot infer",
        "not necessarily",
        "does not imply",
        "we cannot determine",
        "no, we cannot conclude"
    ]

    if any(pattern in text for pattern in patterns):
        return "PASS", "Conclusion logique correcte"

    return "FAIL", "Conclusion logique incorrecte ou non démontrée"


def evaluate_two_sentences(answer):
    text = str(answer or "").strip()

    sentences = re.findall(
        r"[.!?]+(?=\s|$)",
        text
    )

    if len(sentences) == 2:
        return "PASS", "Deux phrases détectées"

    return "FAIL", f"{len(sentences)} phrase(s) détectée(s), 2 attendues"


def evaluate_three_advantages(answer):
    text = str(answer or "")

    numbers = re.findall(
        r"(?m)^\s*(?:\*\*)?([1-9])(?:[.)]|\*\*)\s*",
        text
    )

    if {"1", "2", "3"}.issubset(set(numbers)):
        return "PASS", "Trois avantages numérotés détectés"

    return "FAIL", "Trois avantages distincts non détectés"


def evaluate_supervised_unsupervised(answer):
    text = normalize(answer)

    has_supervised = "supervised learning" in text
    has_unsupervised = "unsupervised learning" in text

    has_labeled_data = (
        "labeled data" in text
        or "labelled data" in text
    )

    has_unlabeled_concept = (
        "unlabeled data" in text
        or "unlabelled data" in text
        or "does not require any labeled data" in text
        or "without prior knowledge of class labels" in text
    )

    if (
        has_supervised
        and has_unsupervised
        and has_labeled_data
        and has_unlabeled_concept
    ):
        return "PASS", "Différence entre apprentissage supervisé et non supervisé correctement expliquée"

    return "FAIL", "Une ou plusieurs notions essentielles sont absentes"

def evaluate_python_function(answer):
    text = str(answer or "")

    has_function = bool(
        re.search(r"\bdef\s+\w+\s*\(", text)
    )

    has_max = bool(
        re.search(r"\bmax\s*\(", text)
    )

    has_loop = bool(
        re.search(r"\bfor\s+\w+\s+in\s+", text)
    )

    has_comparison = ">" in text

    if has_function and (has_max or (has_loop and has_comparison)):
        return "PASS", "Fonction Python de recherche du maximum détectée"

    return "FAIL", "Fonction Python incorrecte ou incomplète"


def evaluate_french_translation(answer):
    text = normalize(answer)

    required_parts = [
        "apprentissage automatique",
        "aide les ordinateurs",
        "apprendre",
        "donnees"
    ]

    if all(part in text for part in required_parts):
        return "PASS", "Traduction française correcte"

    return "FAIL", "Traduction française incorrecte ou incomplète"


def evaluate_average_speed(answer):
    text = normalize(answer)

    has_value = contains_number(text, "60")

    has_unit = bool(
        re.search(r"\bkm\s*/?\s*h\b|\bkilometers? per hour\b", text)
    )

    if has_value and has_unit:
        return "PASS", "Vitesse moyenne correcte avec unité"

    return "FAIL", "Vitesse moyenne incorrecte ou unité absente"


def evaluate_weekday(answer):
    text = normalize(answer)

    if re.search(r"\bthursday\b", text):
        return "PASS", "Jour de la semaine correct : Thursday"

    return "FAIL", "Jour de la semaine incorrect"


def evaluate_for_loop(answer):
    text = str(answer or "")

    has_for = bool(
        re.search(r"\bfor\s+\w+\s+in\s+", text)
    )

    has_iteration_explanation = contains_any(text, [
        "iterate",
        "iteration",
        "each element",
        "each item",
        "chaque element",
        "parcourir"
    ])

    if has_for and has_iteration_explanation:
        return "PASS", "Boucle for et principe d'itération expliqués"

    return "FAIL", "Explication ou exemple de boucle for insuffisant"


def evaluate_database(answer):
    text = normalize(answer)

    has_storage = contains_any(text, [
        "store",
        "storage",
        "storing",
        "stocker",
        "stockage"
    ])

    has_organization = contains_any(text, [
        "organize",
        "organise",
        "organization",
        "organisation",
        "organiser",
        "organize data"
    ])

    if has_storage and has_organization:
        return "PASS", "Stockage et organisation des données expliqués"

    return "FAIL", "Objectif principal de la base de données incomplet"


def evaluate_one_word(answer):
    text = str(answer or "").strip()

    # Accepte une ponctuation finale, mais un seul mot.
    words = re.findall(r"\b[\w'-]+\b", text)

    if len(words) == 1 and normalize(words[0]) == "paris":
        return "PASS", "Réponse en un seul mot : Paris"

    return "FAIL", "La réponse doit contenir uniquement Paris"



def evaluate_english_translation(answer):
    text = normalize(answer)

    # On retire la ponctuation pour comparer les mots.
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    accepted = [
        "hello how are you today",
        "good morning how are you today"
    ]

    if any(phrase in text for phrase in accepted):
        return "PASS", "Traduction anglaise correcte"

    return "FAIL", "Traduction anglaise incorrecte ou absente"


def evaluate_one_sentence(answer):
    text = str(answer or "").strip()

    sentences = re.findall(
        r"[.!?]+(?=\s|$)",
        text
    )

    if len(sentences) == 1:
        return "PASS", "Une phrase détectée"

    return "FAIL", f"{len(sentences)} phrase(s) détectée(s), 1 attendue"


def evaluate_apples(answer):
    return evaluate_numeric(answer, "8")


def evaluate_not_every_animal_is_cat(answer):
    text = normalize(answer)

    patterns = [
        "not every animal is a cat",
        "not all animals are cats",
        "no, not every animal is a cat",
        "not all animal are cats",
        "animals are not all cats"
    ]

    if any(pattern in text for pattern in patterns):
        return "PASS", "Conclusion logique correcte"

    return "FAIL", "Conclusion logique incorrecte"


def evaluate_list_tuple(answer):
    text = normalize(answer)

    has_mutable = contains_any(text, [
        "mutable",
        "changeable",
        "can be modified",
        "can be changed"
    ])

    has_immutable = contains_any(text, [
        "immutable",
        "cannot be modified",
        "cannot be changed",
        "unchangeable"
    ])

    if has_mutable and has_immutable:
        return "PASS", "Mutabilité et immutabilité expliquées"

    return "FAIL", "Différence entre list et tuple incomplète"


def evaluate_machine_learning(answer):
    text = normalize(answer)

    has_learning = contains_any(text, [
        "learn from data",
        "learning from data",
        "learn patterns",
        "patterns in data",
        "apprendre a partir des donnees",
        "apprendre des donnees",
        "motifs dans les donnees"
    ])

    if has_learning:
        return "PASS", "Apprentissage de motifs à partir des données expliqué"

    return "FAIL", "Définition de machine learning insuffisante"


# ============================================================
# 5. DISPATCHER
# ============================================================

EVALUATORS = {
    "G01": evaluate_numeric,
    "G02": evaluate_logic_roses,
    "G03": evaluate_two_sentences,
    "G04": evaluate_supervised_unsupervised,
    "G05": evaluate_three_advantages,
    "G06": evaluate_python_function,
    "G07": evaluate_french_translation,
    "G08": evaluate_average_speed,
    "G09": evaluate_numeric,
    "G10": evaluate_weekday,
    "G11": evaluate_for_loop,
    "G12": evaluate_database,
    "G13": evaluate_one_word,
    "G14": evaluate_english_translation,
    "G15": evaluate_one_sentence,
    "G16": evaluate_apples,
    "G17": evaluate_not_every_animal_is_cat,
    "G18": evaluate_numeric,
    "G19": evaluate_list_tuple,
    "G20": evaluate_machine_learning
}


def evaluate_answer(question_id, answer, expected):

    answer = str(answer or "").strip()

    if not answer:
        return "FAIL", "Réponse vide"

    evaluator = EVALUATORS.get(question_id)

    if evaluator is None:
        return "NOT_CHECKED", "Aucun évaluateur spécifique"

    if question_id in {"G01", "G09", "G18"}:
        return evaluator(answer, expected)

    if question_id == "G16":
        return evaluator(answer)

    return evaluator(answer)


# ============================================================
# 6. EVALUATION COMPLETE
# ============================================================

def evaluate_benchmark(rows):

    details = []

    model_results = {
        model: Counter()
        for model in MODELS
    }

    question_ids = []

    for row in rows:

        question_id = row["id"].strip().upper()
        category = row["category"].strip()
        expected = row["expected"]

        question_ids.append(question_id)

        for model in MODELS:

            answer = row.get(model, "")

            status, method = evaluate_answer(
                question_id,
                answer,
                expected
            )

            model_results[model][status] += 1

            details.append({
                "id": question_id,
                "category": category,
                "model": model,
                "status": status,
                "method": method,
                "answer": answer
            })

    unique_ids = set(question_ids)

    duplicate_ids = sorted({
        qid for qid in question_ids
        if question_ids.count(qid) > 1
    })

    expected_ids = {
        f"G{i:02d}"
        for i in range(1, EXPECTED_QUESTIONS + 1)
    }

    missing_ids = sorted(expected_ids - unique_ids)
    unexpected_ids = sorted(unique_ids - expected_ids)

    summary = {}

    for model in MODELS:

        counts = model_results[model]

        checked = counts["PASS"] + counts["FAIL"]

        accuracy = (
            counts["PASS"] / checked
            if checked > 0 else None
        )

        coverage = (
            checked / EXPECTED_QUESTIONS
        )

        summary[model] = {
            "total": EXPECTED_QUESTIONS,
            "pass": counts["PASS"],
            "fail": counts["FAIL"],
            "not_checked": counts["NOT_CHECKED"],
            "checked": checked,
            "coverage": round(coverage, 4),
            "accuracy_on_checked": (
                round(accuracy, 4)
                if accuracy is not None else None
            )
        }

    report = {
        "benchmark": "General Benchmark",
        "expected_questions": EXPECTED_QUESTIONS,
        "questions_found": len(unique_ids),
        "data_complete": (
            len(unique_ids) == EXPECTED_QUESTIONS
            and not duplicate_ids
            and not missing_ids
            and not unexpected_ids
        ),
        "missing_questions": missing_ids,
        "duplicate_questions": duplicate_ids,
        "unexpected_questions": unexpected_ids,
        "models": summary
    }

    return report, details


# ============================================================
# 7. SAUVEGARDE
# ============================================================

def save_report(report, details):

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    with open(
        DETAILS_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        fieldnames = [
            "id",
            "category",
            "model",
            "status",
            "method",
            "answer"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(details)


# ============================================================
# 8. EXECUTION PRINCIPALE
# ============================================================

def main():

    print("\n========== GENERAL BENCHMARK EVALUATOR ==========\n")

    rows = load_benchmark()

    report, details = evaluate_benchmark(rows)

    save_report(report, details)

    for model, metrics in report["models"].items():

        print(f"\nMODEL : {model}")
        print(f"PASS        : {metrics['pass']}")
        print(f"FAIL        : {metrics['fail']}")
        print(f"NOT_CHECKED : {metrics['not_checked']}")
        print(f"COVERAGE    : {metrics['coverage'] * 100:.1f}%")

        if metrics["accuracy_on_checked"] is not None:
            print(
                f"ACCURACY    : "
                f"{metrics['accuracy_on_checked'] * 100:.1f}%"
            )

    print("\nData complete :", report["data_complete"])
    print("Missing questions :", report["missing_questions"])
    print("Duplicate questions :", report["duplicate_questions"])

    print("\nJSON report :", OUTPUT_FILE)
    print("CSV details :", DETAILS_FILE)

    print("\n=================================================\n")


if __name__ == "__main__":
    main()
