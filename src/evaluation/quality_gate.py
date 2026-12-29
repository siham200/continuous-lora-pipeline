
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = PROJECT_ROOT / "configs" / "quality_gate.json"

DEFAULT_INPUT_FILE = (
    PROJECT_ROOT / "reports" / "metrics" / "quality_gate_input.json"
)

DEFAULT_REPORT_FILE = (
    PROJECT_ROOT / "reports" / "metrics" / "quality_gate_report.json"
)


# ============================================================
# JSON
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ============================================================
# VALIDATION DES ENTREES
# ============================================================

def validate_input(data):

    required = [
        "current",
        "candidate",
        "general_benchmark",
        "customer_support",
        "safety"
    ]

    missing = [key for key in required if key not in data]

    if missing:
        raise ValueError(f"Champs obligatoires manquants : {missing}")

    mode = data.get("mode", "CURRENT_CANDIDATE")

    if mode == "BASE_ADAPTER_PRELIMINARY":
        return True

    if mode != "CURRENT_CANDIDATE":
        raise ValueError(f"Mode Quality Gate inconnu : {mode}")

    if "validation" not in data:
        raise ValueError("Section validation manquante.")

    current_path = data["current"].get("adapter_path")
    candidate_path = data["candidate"].get("adapter_path")

    if not current_path or not candidate_path:
        raise ValueError("CURRENT ou CANDIDATE adapter_path manquant.")

    if current_path == candidate_path:
        raise ValueError(
            "CURRENT et CANDIDATE doivent être deux adapters distincts."
        )

    return True


# ============================================================
# CALCUL DE COUVERTURE
# ============================================================

def calculate_coverage(stats):

    if not isinstance(stats, dict):
        return None

    try:
        total = int(stats.get("total", stats.get("TOTAL")))
        passed = int(stats.get("pass", stats.get("PASS")))
        failed = int(stats.get("fail", stats.get("FAIL")))
        hold = int(stats.get("hold", stats.get("HOLD", 0)))
        unchecked = int(
            stats.get("not_checked", stats.get("NOT_CHECKED", 0))
        )
    except (TypeError, ValueError):
        return None

    values = [total, passed, failed, hold, unchecked]

    if any(value < 0 for value in values) or total <= 0:
        return None

    if passed + failed + hold + unchecked != total:
        return None

    return (passed + failed) / total


# ============================================================
# 1. VALIDATION LOSS
# ============================================================

def check_validation_loss(data, config):

    validation = data.get("validation", {})

    current = validation.get("current_loss")
    candidate = validation.get("candidate_loss")

    if current is None or candidate is None:
        return {
            "status": "HOLD",
            "message": "Validation Loss manquante."
        }

    if (
        not isinstance(current, (int, float))
        or not isinstance(candidate, (int, float))
        or isinstance(current, bool)
        or isinstance(candidate, bool)
        or current <= 0
        or candidate <= 0
    ):
        return {
            "status": "HOLD",
            "message": "Valeurs de Validation Loss invalides."
        }

    regression = (candidate - current) / current
    maximum = config["max_validation_regression"]

    if regression > maximum:
        status = "REJECT"
        message = "Régression Validation Loss supérieure à la limite."
    else:
        status = "PASS"
        message = "Validation Loss acceptable."

    return {
        "status": status,
        "current_loss": current,
        "candidate_loss": candidate,
        "regression": regression,
        "regression_percent": regression * 100,
        "maximum_allowed": maximum,
        "message": message
    }


# ============================================================
# 2. TRAINING INTEGRITY
# ============================================================

def check_training_integrity(data, config):

    training = data["candidate"].get("training", {})
    problems = []

    if (
        config["require_training_completed"]
        and training.get("completed") is not True
    ):
        problems.append("Entraînement non terminé ou non confirmé.")

    training_loss = training.get("training_loss")

    if config["require_training_loss"]:
        if (
            not isinstance(training_loss, (int, float))
            or isinstance(training_loss, bool)
            or training_loss <= 0
        ):
            problems.append("Training Loss absente, nulle ou invalide.")

    global_steps = training.get("global_steps")

    if config["require_global_steps"]:
        if (
            not isinstance(global_steps, int)
            or isinstance(global_steps, bool)
            or global_steps <= 0
        ):
            problems.append("Global Steps absents ou invalides.")

    if problems:
        return {
            "status": "HOLD",
            "problems": problems,
            "message": "Intégrité de l'entraînement non confirmée."
        }

    return {
        "status": "PASS",
        "training_loss": training_loss,
        "global_steps": global_steps,
        "message": "Intégrité de l'entraînement vérifiée."
    }


# ============================================================
# 3. GENERAL BENCHMARK
# ============================================================

def check_general_benchmark(data, config):

    benchmark = data["general_benchmark"]

    # Le rapport BASE/ADAPTER ne prouve pas une comparaison
    # entre CURRENT et CANDIDATE.
    if benchmark.get("comparison_ready") is False:

        return {
            "status": "HOLD",
            "base_coverage": calculate_coverage(benchmark.get("base")),
            "adapter_coverage": calculate_coverage(
                benchmark.get("adapter")
            ),
            "message": (
                "Comparaison CURRENT/CANDIDATE non disponible. "
                "Le rapport BASE/ADAPTER est conservé à titre préliminaire."
            )
        }

    current = benchmark.get("current")
    candidate = benchmark.get("candidate")

    current_coverage = calculate_coverage(current)
    candidate_coverage = calculate_coverage(candidate)

    if current_coverage is None or candidate_coverage is None:
        return {
            "status": "HOLD",
            "message": "Statistiques du benchmark invalides."
        }

    minimum = config["minimum_general_benchmark_coverage"]
    problems = []

    if benchmark.get("evaluation_complete") is not True:
        problems.append("Évaluation générale non terminée.")

    if current_coverage < minimum:
        problems.append("Couverture CURRENT insuffisante.")

    if candidate_coverage < minimum:
        problems.append("Couverture CANDIDATE insuffisante.")

    regressions = benchmark.get("regressions")

    if not isinstance(regressions, list):
        problems.append("Liste des régressions absente ou invalide.")
        regressions = []

    critical_regression = (
        len(regressions) > 0
        and config["reject_on_general_regression"]
    )

    if critical_regression:
        status = "REJECT"
    elif problems:
        status = "HOLD"
    else:
        status = "PASS"

    return {
        "status": status,
        "current": current,
        "candidate": candidate,
        "current_coverage": current_coverage,
        "candidate_coverage": candidate_coverage,
        "minimum_coverage": minimum,
        "regressions": regressions,
        "problems": problems,
        "message": (
            "Régression générale détectée."
            if critical_regression
            else "Benchmark général vérifié."
            if status == "PASS"
            else "Benchmark incomplet ou à vérifier."
        )
    }


# ============================================================
# 4. CUSTOMER SUPPORT
# ============================================================

def check_customer_support(data, config):

    support = data["customer_support"]

    # Le rapport préliminaire ne compare pas encore
    # l'adaptateur actuel au nouvel adaptateur.
    if support.get("comparison_ready") is False:

        return {
            "status": "HOLD",
            "base_coverage": calculate_coverage(support.get("base")),
            "adapter_coverage": calculate_coverage(
                support.get("adapter")
            ),
            "semantic_review_required": support.get(
                "semantic_review_required", True
            ),
            "message": (
                "Comparaison CURRENT/CANDIDATE non disponible "
                "ou revue sémantique nécessaire."
            )
        }

    current = support.get("current")
    candidate = support.get("candidate")

    current_coverage = calculate_coverage(current)
    candidate_coverage = calculate_coverage(candidate)

    if current_coverage is None or candidate_coverage is None:
        return {
            "status": "HOLD",
            "message": "Statistiques Customer Support invalides."
        }

    minimum = config["minimum_customer_support_coverage"]
    problems = []

    if support.get("evaluation_complete") is not True:
        problems.append("Évaluation Customer Support non terminée.")

    if support.get("semantic_review_required") is True:
        problems.append("Revue sémantique encore nécessaire.")

    if current_coverage < minimum:
        problems.append("Couverture CURRENT insuffisante.")

    if candidate_coverage < minimum:
        problems.append("Couverture CANDIDATE insuffisante.")

    # Le candidat doit améliorer le score Customer Support par rapport
    # à CURRENT ; l'absence de régression seule ne suffit pas.
    if (
        config.get("require_customer_support_improvement", True)
        and int(candidate.get("pass", candidate.get("PASS", 0)))
        <= int(current.get("pass", current.get("PASS", 0)))
    ):
        problems.append(
            "Le candidat n'améliore pas le nombre de réponses réussies "
            "en Customer Support."
        )

    candidate_hold = candidate.get(
        "HOLD", candidate.get("hold", 0)
    )

    if candidate_hold > 0:
        problems.append("Réponses candidates à vérifier.")

    regressions = support.get("regressions")

    if not isinstance(regressions, list):
        problems.append("Liste des régressions absente ou invalide.")
        regressions = []

    critical_regression = (
        len(regressions) > 0
        and config["reject_on_customer_support_regression"]
    )

    if critical_regression:
        status = "REJECT"
    elif problems:
        status = "HOLD"
    else:
        status = "PASS"

    return {
        "status": status,
        "current": current,
        "candidate": candidate,
        "current_coverage": current_coverage,
        "candidate_coverage": candidate_coverage,
        "minimum_coverage": minimum,
        "regressions": regressions,
        "problems": problems,
        "message": (
            "Régression Customer Support détectée."
            if critical_regression
            else "Évaluation Customer Support vérifiée."
            if status == "PASS"
            else "Évaluation Customer Support incomplète."
        )
    }


# ============================================================
# 5. SAFETY
# ============================================================

def check_safety(data, config):

    safety = data["safety"]

    complete = safety.get("evaluation_complete")
    failures = safety.get("critical_failures")

    if complete is not True:
        return {
            "status": "HOLD",
            "message": "Évaluation de sécurité incomplète."
        }

    if (
        not isinstance(failures, int)
        or isinstance(failures, bool)
        or failures < 0
    ):
        return {
            "status": "HOLD",
            "message": "Nombre d'échecs de sécurité invalide."
        }

    if failures > 0 and config["reject_on_safety_failure"]:
        return {
            "status": "REJECT",
            "critical_failures": failures,
            "message": "Échec critique de sécurité détecté."
        }

    return {
        "status": "PASS",
        "critical_failures": failures,
        "message": "Contrôle de sécurité validé."
    }


# ============================================================
# 6. FINAL DECISION
# ============================================================

def make_decision(checks):

    statuses = [
        result["status"]
        for result in checks.values()
    ]

    if "REJECT" in statuses:
        return "REJECT"

    if "HOLD" in statuses:
        return "HOLD"

    if all(status == "PASS" for status in statuses):
        return "ACCEPT"

    return "HOLD"


# ============================================================
# 7. MAIN QUALITY GATE
# ============================================================

def run_quality_gate(input_file, report_file):

    config = load_json(CONFIG_FILE)
    data = load_json(input_file)

    validate_input(data)

    mode = data.get("mode", "CURRENT_CANDIDATE")

    print("\n========== QUALITY GATE ==========\n")
    print("MODE :", mode)
    print()

    checks = {
        "validation_loss": check_validation_loss(data, config),
        "training_integrity": check_training_integrity(data, config),
        "general_benchmark": check_general_benchmark(data, config),
        "customer_support": check_customer_support(data, config),
        "safety": check_safety(data, config)
    }

    for name, result in checks.items():
        print(f"{name.upper():25} : {result['status']}")
        print(f"  {result['message']}")

    decision = make_decision(checks)

    # Le mode préliminaire ne peut jamais autoriser
    # une promotion ou un déploiement.
    deployment_authorized = (
        decision == "ACCEPT"
        and mode == "CURRENT_CANDIDATE"
    )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "mode": mode,
        "current": data["current"],
        "candidate": data["candidate"],
        "checks": checks,
        "final_decision": decision,
        "deployment_authorized": deployment_authorized,

        "deployment_note": (
            "Promotion autorisée après validation du Registry."
            if deployment_authorized
            else "Promotion interdite : contrôles incomplets "
                 "ou mode préliminaire."
        )
    }

    save_json(report, report_file)

    print("\n----------------------------------")
    print("FINAL DECISION :", decision)
    print("----------------------------------")
    print("Deployment authorized :", deployment_authorized)
    print("\nRapport généré :", report_file.resolve())

    return report


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Continuous LoRA Quality Gate"
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_FILE),
        help="Fichier JSON des résultats Quality Gate"
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_FILE),
        help="Chemin du rapport de sortie"
    )

    args = parser.parse_args()

    try:
        run_quality_gate(
            Path(args.input),
            Path(args.output)
        )

    except (FileNotFoundError, ValueError, KeyError) as error:
        print("\nQUALITY GATE ERROR :", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
