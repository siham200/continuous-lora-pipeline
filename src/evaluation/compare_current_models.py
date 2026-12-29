import csv
import json
import importlib.util
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "reports" / "metrics"

INPUT_FILE = METRICS / "benchmark_current_candidate.csv"
REPORT_FILE = METRICS / "benchmark_current_evaluation_report.json"
DETAILS_FILE = METRICS / "benchmark_current_evaluation_details.csv"
COMPARISON_FILE = METRICS / "benchmark_current_comparison.csv"

EVALUATOR_FILE = Path(__file__).with_name("benchmark_evaluator.py")


def load_existing_evaluator():
    spec = importlib.util.spec_from_file_location(
        "benchmark_evaluator",
        EVALUATOR_FILE,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Impossible de charger benchmark_evaluator.py")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Réutilisation des mêmes règles pour BASE et CURRENT.
    module.MODELS = ["BASE", "CURRENT"]

    return module


def load_rows():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(INPUT_FILE)

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    required = {"id", "category", "question", "expected", "BASE", "CURRENT"}

    if not rows:
        raise ValueError("Le benchmark est vide.")

    missing = required - set(rows[0].keys())

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    return rows


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    METRICS.mkdir(parents=True, exist_ok=True)

    evaluator = load_existing_evaluator()
    rows = load_rows()

    report, details = evaluator.evaluate_benchmark(rows)

    # Comparaison question par question.
    by_question = defaultdict(dict)

    for item in details:
        by_question[item["id"]][item["model"]] = item

    comparisons = []
    regressions = []
    improvements = []

    for question_id, models in sorted(by_question.items()):
        base = models.get("BASE", {})
        current = models.get("CURRENT", {})

        base_status = base.get("status", "NOT_CHECKED")
        current_status = current.get("status", "NOT_CHECKED")

        item = {
            "id": question_id,
            "BASE_status": base_status,
            "CURRENT_status": current_status,
            "comparison": "UNCHANGED",
        }

        if base_status == "PASS" and current_status == "FAIL":
            item["comparison"] = "REGRESSION"
            regressions.append(question_id)

        elif base_status == "FAIL" and current_status == "PASS":
            item["comparison"] = "IMPROVEMENT"
            improvements.append(question_id)

        comparisons.append(item)

    base_summary = report["models"]["BASE"]
    current_summary = report["models"]["CURRENT"]

    base_accuracy = base_summary["accuracy_on_checked"]
    current_accuracy = current_summary["accuracy_on_checked"]

    accuracy_delta = None

    if base_accuracy is not None and current_accuracy is not None:
        accuracy_delta = round(current_accuracy - base_accuracy, 4)

    report["comparison"] = {
        "accuracy_delta_CURRENT_minus_BASE": accuracy_delta,
        "pass_delta": current_summary["pass"] - base_summary["pass"],
        "regressions": regressions,
        "regression_count": len(regressions),
        "improvements": improvements,
        "improvement_count": len(improvements),
    }

    report["evaluation_type"] = "RULE_BASED_AUTOMATIC"
    report["semantic_review_required"] = True

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    save_csv(
        DETAILS_FILE,
        details,
        ["id", "category", "model", "status", "method", "answer"],
    )

    save_csv(
        COMPARISON_FILE,
        comparisons,
        ["id", "BASE_status", "CURRENT_status", "comparison"],
    )

    print("\n========== EVALUATION BASE / CURRENT ==========")
    print("Questions trouvées :", report["questions_found"])
    print("Données complètes :", report["data_complete"])

    for model in ["BASE", "CURRENT"]:
        result = report["models"][model]
        print(f"\n{model}")
        print("  PASS :", result["pass"])
        print("  FAIL :", result["fail"])
        print("  NOT_CHECKED :", result["not_checked"])
        print("  Coverage :", result["coverage"])
        print("  Accuracy :", result["accuracy_on_checked"])

    print("\nComparaison")
    print("  Différence de précision :", accuracy_delta)
    print("  Régressions :", regressions)
    print("  Améliorations :", improvements)

    print("\nRapports créés :")
    print(REPORT_FILE)
    print(DETAILS_FILE)
    print(COMPARISON_FILE)

    print("\nATTENTION : ce résultat automatique ne remplace pas")
    print("une validation sémantique humaine.")


if __name__ == "__main__":
    main()