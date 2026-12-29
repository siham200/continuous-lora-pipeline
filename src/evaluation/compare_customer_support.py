
import csv
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "reports" / "metrics"

INPUT_FILE = METRICS_DIR / "qualitative_current_candidate.json"

REPORT_FILE = METRICS_DIR / "customer_support_current_evaluation_report.json"
DETAILS_FILE = METRICS_DIR / "customer_support_current_evaluation_details.csv"
COMPARISON_FILE = METRICS_DIR / "customer_support_current_comparison.csv"

EVALUATOR_FILE = Path(__file__).with_name("customer_support_evaluator.py")


def load_existing_evaluator():
    spec = importlib.util.spec_from_file_location(
        "customer_support_evaluator_module",
        EVALUATOR_FILE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Utiliser les règles existantes sans modifier le fichier historique.
    module.MODELS = {
        "BASE": "base_answer",
        "CURRENT": "current_answer"
    }

    return module


def main():
    print("\n========== CUSTOMER SUPPORT BASE / CURRENT ==========")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        rows = json.load(f)

    if not isinstance(rows, list) or not rows:
        raise ValueError("Le fichier JSON est vide ou invalide.")

    if len(rows) != 5:
        raise ValueError(
            f"5 questions Customer Support attendues, "
            f"{len(rows)} trouvées."
        )

    required_fields = [
        "question",
        "base_answer",
        "current_answer"
    ]

    for index, row in enumerate(rows, start=1):
        for field in required_fields:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(
                    f"Champ absent ou vide : {field}, question {index}"
                )

    evaluator = load_existing_evaluator()

    summary, details = evaluator.evaluate_dataset(rows)

    print(f"\nQuestions évaluées : {len(rows)}")

    for model in ("BASE", "CURRENT"):
        result = summary[model]
        total = result["total"]

        print(f"\n{model}")
        print(f"  PASS : {result['pass']}")
        print(f"  FAIL : {result['fail']}")
        print(f"  HOLD : {result['hold']}")
        print(f"  Taux PASS : {result['pass'] / total:.1%}")
        print("  Méthode : règles automatiques préliminaires")

    comparison_rows = []

    for model in ("BASE", "CURRENT"):
        result = summary[model]
        comparison_rows.append({
            "model": model,
            "total": result["total"],
            "pass": result["pass"],
            "fail": result["fail"],
            "hold": result["hold"],
            "pass_rate": round(result["pass"] / result["total"], 4)
        })

    base_rate = summary["BASE"]["pass"] / summary["BASE"]["total"]
    current_rate = summary["CURRENT"]["pass"] / summary["CURRENT"]["total"]

    report = {
        "evaluation": "Customer Support",
        "input_file": str(INPUT_FILE),
        "questions_count": len(rows),
        "models": summary,
        "comparison": {
            "pass_rate_delta": round(current_rate - base_rate, 4),
            "interpretation": (
                "Positive means CURRENT has a higher automatic PASS rate; "
                "negative means BASE has a higher automatic PASS rate."
            )
        },
        "evaluation_limitations": {
            "evaluation_method": "Rule-based preliminary evaluation",
            "semantic_review_required": True,
            "candidate_evaluated": False
        }
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    fieldnames = [
        "id", "model", "question", "answer",
        "relevance", "quality", "quality_reason",
        "security", "security_reason",
        "placeholders", "placeholder_reason", "overall"
    ]

    with open(DETAILS_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details)

    with open(COMPARISON_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "total", "pass", "fail", "hold", "pass_rate"]
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\nComparaison BASE / CURRENT")
    print(f"Différence du taux PASS : {current_rate - base_rate:+.1%}")

    print("\nRapports créés :")
    print(REPORT_FILE)
    print(DETAILS_FILE)
    print(COMPARISON_FILE)

    print(
        "\nATTENTION : évaluation automatique préliminaire. "
        "Une validation sémantique humaine reste nécessaire."
    )


if __name__ == "__main__":
    main()
