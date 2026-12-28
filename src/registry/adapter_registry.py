
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_DIR = PROJECT_ROOT / "models" / "registry"

REGISTRY_FILE = REGISTRY_DIR / "adapter_registry.json"

DEFAULT_QUALITY_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "metrics"
    / "quality_gate_report.json"
)


# ============================================================
# UTILITIES
# ============================================================

def now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry):

    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    temporary_file = REGISTRY_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(
            registry,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(REGISTRY_FILE)


def load_registry():

    if not REGISTRY_FILE.exists():
        raise FileNotFoundError(
            "Registry non initialisé. "
            "Exécute d'abord la commande init."
        )

    registry = load_json(REGISTRY_FILE)

    if not isinstance(registry.get("adapters"), dict):
        raise ValueError("Structure du registry invalide.")

    return registry


def validate_identifier(value, label):

    if not value or not value.strip():
        raise ValueError(f"{label} obligatoire.")

    if any(char.isspace() for char in value):
        raise ValueError(f"{label} ne doit pas contenir d'espaces.")


# ============================================================
# 1. INITIALISATION
# ============================================================

def initialize_registry(
    adapter_id,
    version,
    adapter_path,
    storage
):

    validate_identifier(adapter_id, "Adapter ID")

    if REGISTRY_FILE.exists():
        raise ValueError(
            "Le Registry existe déjà. "
            "Ne pas réinitialiser un registre existant."
        )

    adapter = {
        "adapter_id": adapter_id,
        "version": version,
        "adapter_path": adapter_path,
        "storage": storage,
        "status": "ACCEPTED",
        "created_at": now(),
        "accepted_at": now(),
        "source": "INITIAL_ADAPTER",
        "quality_gate_decision": "INITIALIZED",
        "mlflow_run_id": None
    }

    registry = {
        "schema_version": 1,
        "created_at": now(),
        "updated_at": now(),
        "current_adapter_id": adapter_id,
        "adapters": {
            adapter_id: adapter
        },
        "history": []
    }

    save_registry(registry)

    print("\nREGISTRY INITIALIZED")
    print("Current adapter :", adapter_id)
    print("Version         :", version)
    print("Storage         :", storage)
    print("Registry file   :", REGISTRY_FILE)


# ============================================================
# 2. ENREGISTRER UN CANDIDAT
# ============================================================

def register_candidate(
    adapter_id,
    version,
    adapter_path,
    storage,
    mlflow_run_id=None
):

    validate_identifier(adapter_id, "Adapter ID")

    registry = load_registry()

    if adapter_id in registry["adapters"]:
        raise ValueError(
            f"L'adapter {adapter_id} existe déjà."
        )

    if adapter_id == registry["current_adapter_id"]:
        raise ValueError(
            "Le candidat ne peut pas être l'adapter courant."
        )

    candidate = {
        "adapter_id": adapter_id,
        "version": version,
        "adapter_path": adapter_path,
        "storage": storage,
        "status": "PENDING",
        "created_at": now(),
        "accepted_at": None,
        "source": "CONTINUOUS_TRAINING",
        "quality_gate_decision": "NOT_EVALUATED",
        "mlflow_run_id": mlflow_run_id
    }

    registry["adapters"][adapter_id] = candidate
    registry["updated_at"] = now()

    save_registry(registry)

    print("\nCANDIDATE REGISTERED")
    print("Adapter ID :", adapter_id)
    print("Version    :", version)
    print("Status     : PENDING")


# ============================================================
# 3. PROMOTION APRES QUALITY GATE
# ============================================================


def promote_candidate(adapter_id, quality_report_path):

    registry = load_registry()

    if adapter_id not in registry["adapters"]:
        raise ValueError("Adapter candidat introuvable.")

    candidate = registry["adapters"][adapter_id]

    if candidate["status"] not in ["PENDING", "ON_HOLD"]:
        raise ValueError("Le candidat n'est pas en attente d'évaluation.")

    current_id = registry["current_adapter_id"]
    current = registry["adapters"][current_id]

    report = load_json(Path(quality_report_path))

    if report.get("mode") != "CURRENT_CANDIDATE":
        raise ValueError(
            "Le rapport doit provenir du mode CURRENT_CANDIDATE."
        )

    report_current = report.get("current", {})
    report_candidate = report.get("candidate", {})

    if report_current.get("adapter_path") != current.get("adapter_path"):
        raise ValueError("Le CURRENT du rapport ne correspond pas au registre.")

    if report_candidate.get("adapter_path") != candidate.get("adapter_path"):
        raise ValueError("Le CANDIDATE du rapport ne correspond pas au registre.")

    decision = report.get("final_decision")
    authorized = report.get("deployment_authorized")

    # REJECT
    if decision == "REJECT":

        candidate["status"] = "REJECTED"
        candidate["quality_gate_decision"] = "REJECT"
        candidate["rejection_reason"] = report.get(
            "reason", "Quality Gate rejected the candidate."
        )
        candidate["rejected_at"] = now()

        registry["updated_at"] = now()
        save_registry(registry)

        print("\nCANDIDATE REJECTED")
        print("Current adapter preserved :", current_id)
        return

    # HOLD
    if decision == "HOLD":

        candidate["status"] = "ON_HOLD"
        candidate["quality_gate_decision"] = "HOLD"
        candidate["hold_reason"] = report.get(
            "reason", "Additional evaluation required."
        )

        registry["updated_at"] = now()
        save_registry(registry)

        print("\nCANDIDATE ON HOLD")
        print("Current adapter preserved :", current_id)
        return

    # ACCEPT
    if decision != "ACCEPT" or authorized is not True:
        raise ValueError(
            "Promotion refusée : décision invalide ou déploiement non autorisé."
        )

    current["status"] = "ARCHIVED"

    candidate["status"] = "ACCEPTED"
    candidate["accepted_at"] = now()
    candidate["quality_gate_decision"] = "ACCEPT"

    registry["history"].append(current_id)
    registry["current_adapter_id"] = adapter_id
    registry["updated_at"] = now()

    save_registry(registry)

    print("\nADAPTER PROMOTED SUCCESSFULLY")
    print("Previous adapter :", current_id)
    print("Current adapter  :", adapter_id)
    print("Version          :", candidate["version"])

# ============================================================
# 4. REFUSER UN CANDIDAT
# ============================================================

def reject_candidate(adapter_id, reason):

    registry = load_registry()

    if adapter_id not in registry["adapters"]:
        raise ValueError("Adapter introuvable.")

    candidate = registry["adapters"][adapter_id]

    if candidate["status"] != "PENDING":
        raise ValueError(
            "Seul un adapter PENDING peut être refusé."
        )

    candidate["status"] = "REJECTED"
    candidate["quality_gate_decision"] = "REJECT"
    candidate["rejection_reason"] = reason
    candidate["rejected_at"] = now()

    registry["updated_at"] = now()

    save_registry(registry)

    print("\nADAPTER REJECTED")
    print("Adapter :", adapter_id)
    print("Reason  :", reason)


# ============================================================
# 5. ROLLBACK
# ============================================================

def rollback():

    registry = load_registry()

    if not registry["history"]:
        raise ValueError(
            "Aucune ancienne version disponible pour rollback."
        )

    current_id = registry["current_adapter_id"]
    previous_id = registry["history"].pop()

    current = registry["adapters"][current_id]
    previous = registry["adapters"][previous_id]

    if previous.get("status") != "ARCHIVED":
        raise ValueError(
            "L'ancienne version n'est pas dans l'état ARCHIVED."
        )

    current["status"] = "ARCHIVED"

    previous["status"] = "ACCEPTED"
    previous["accepted_at"] = now()

    registry["current_adapter_id"] = previous_id
    registry["updated_at"] = now()

    save_registry(registry)

    print("\nROLLBACK SUCCESSFUL")
    print("Previous current :", current_id)
    print("Restored adapter :", previous_id)
    print("Version          :", previous["version"])


# ============================================================
# 6. AFFICHER LE REGISTRY
# ============================================================

def show_registry():

    registry = load_registry()

    current_id = registry["current_adapter_id"]

    print("\n========== ADAPTER REGISTRY ==========\n")

    print("CURRENT ADAPTER :", current_id)

    print("\nADAPTER VERSIONS:\n")

    for adapter_id, adapter in registry["adapters"].items():

        marker = " <-- CURRENT" if adapter_id == current_id else ""

        print("----------------------------------")
        print("ID      :", adapter_id)
        print("Version :", adapter["version"])
        print("Status  :", adapter["status"])
        print("Path    :", adapter["adapter_path"])
        print("Storage :", adapter["storage"])
        print("Source  :", adapter["source"])
        print("MLflow  :", adapter.get("mlflow_run_id"))
        print("Created :", adapter["created_at"] + marker)

    print("\nHISTORY :", registry["history"])
    print("\nRegistry file :", REGISTRY_FILE)


# ============================================================
# 7. COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Continuous LoRA Adapter Registry"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # INIT
    init_parser = subparsers.add_parser("init")

    init_parser.add_argument("--id", required=True)
    init_parser.add_argument("--version", required=True)
    init_parser.add_argument("--path", required=True)

    init_parser.add_argument(
        "--storage",
        choices=["local", "google_drive_colab"],
        default="google_drive_colab"
    )

    # REGISTER
    register_parser = subparsers.add_parser("register")

    register_parser.add_argument("--id", required=True)
    register_parser.add_argument("--version", required=True)
    register_parser.add_argument("--path", required=True)

    register_parser.add_argument(
        "--storage",
        choices=["local", "google_drive_colab"],
        default="google_drive_colab"
    )

    register_parser.add_argument("--mlflow-run-id")

    # PROMOTE
    promote_parser = subparsers.add_parser("promote")

    promote_parser.add_argument("--id", required=True)

    promote_parser.add_argument(
        "--report",
        default=str(DEFAULT_QUALITY_REPORT)
    )

    # REJECT
    reject_parser = subparsers.add_parser("reject")

    reject_parser.add_argument("--id", required=True)
    reject_parser.add_argument("--reason", required=True)

    # ROLLBACK
    subparsers.add_parser("rollback")

    # STATUS
    subparsers.add_parser("status")

    args = parser.parse_args()

    if args.command == "init":

        initialize_registry(
            args.id,
            args.version,
            args.path,
            args.storage
        )

    elif args.command == "register":

        register_candidate(
            args.id,
            args.version,
            args.path,
            args.storage,
            args.mlflow_run_id
        )

    elif args.command == "promote":

        promote_candidate(
            args.id,
            args.report
        )

    elif args.command == "reject":

        reject_candidate(
            args.id,
            args.reason
        )

    elif args.command == "rollback":

        rollback()

    elif args.command == "status":

        show_registry()


if __name__ == "__main__":
    main()
