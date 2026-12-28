
import json
from pathlib import Path

import mlflow


# --------------------------------------------------
# 1. Chemins du projet
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "reports" / "metrics"
DB_PATH = ROOT / "mlflow.db"

BASE_FILE = METRICS_DIR / "base_validation.json"
CYCLES_FILE = METRICS_DIR / "cycle_history.json"
TEST_FILE = METRICS_DIR / "final_test_metrics.json"

EXPERIMENT_NAME = "continuous-lora-pipeline"
IMPORT_ID = "colab_existing_results_v1"


# --------------------------------------------------
# 2. Vérifier les fichiers
# --------------------------------------------------

required_files = [
    BASE_FILE,
    CYCLES_FILE,
    TEST_FILE,
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

with open(BASE_FILE, "r", encoding="utf-8") as f:
    base_data = json.load(f)

with open(CYCLES_FILE, "r", encoding="utf-8") as f:
    cycles_data = json.load(f)

with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = json.load(f)


# --------------------------------------------------
# 3. Configuration MLflow
# --------------------------------------------------

mlflow.set_tracking_uri(
    f"sqlite:///{DB_PATH.as_posix()}"
)

experiment = mlflow.set_experiment(EXPERIMENT_NAME)


def already_imported(run_type):
    """Évite de créer deux fois le même run à chaque exécution."""

    existing = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.source_import_id = '{IMPORT_ID}' "
            f"and tags.run_type = '{run_type}'"
        ),
        max_results=1,
    )

    return not existing.empty


def log_common_params():
    mlflow.log_params({
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "method": "QLoRA",
        "quantization": "4-bit NF4",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "learning_rate": 0.0001,
        "domain": "Customer Support",
        "environment": "Google Colab Free",
    })


def start_imported_run(run_name, run_type):
    return mlflow.start_run(
        run_name=run_name,
        tags={
            "source_import_id": IMPORT_ID,
            "run_type": run_type,
            "source": "Google Colab / Google Drive",
            "import_type": "historical_results",
        },
    )


# --------------------------------------------------
# 4. Enregistrer le modèle de base
# --------------------------------------------------

if not already_imported("BASE"):

    with start_imported_run("BASE", "BASE"):

        mlflow.log_params({
            "base_model": base_data["model"],
            "validation_examples": base_data["validation_examples"],
        })

        mlflow.log_metrics({
            "validation_loss":
                base_data["validation"]["validation_loss"],
            "perplexity":
                base_data["validation"]["perplexity"],
            "supervised_tokens":
                base_data["validation"]["supervised_tokens"],
        })

        mlflow.log_artifact(str(BASE_FILE))

        print("BASE enregistré.")


# --------------------------------------------------
# 5. Enregistrer les cinq cycles
# --------------------------------------------------

for cycle in cycles_data:

    cycle_number = cycle["cycle"]
    run_type = f"CYCLE_{cycle_number:02d}"

    if already_imported(run_type):
        print(f"{run_type} existe déjà : ignoré.")
        continue

    with start_imported_run(run_type, run_type):

        log_common_params()

        mlflow.log_params({
            "cycle": cycle_number,
            "examples_used": cycle["examples_used"],
            "global_steps": cycle["global_steps"],
            "quick_test_mode": cycle["quick_test_mode"],
            "max_validation_regression":
                cycle["max_validation_regression"],
        })

        mlflow.log_metrics({
            "training_loss": cycle["training_loss"],
            "validation_loss": cycle["validation_loss"],
            "perplexity": cycle["perplexity"],
            "duration_seconds": cycle["duration_seconds"],
            "gpu_peak_memory_gb": cycle["gpu_peak_memory_gb"],
        })

        mlflow.set_tags({
            "cycle_status": cycle["status"],
            "training_completed": str(
                cycle["training_completed"]
            ),
            "created_at_utc": cycle["created_at_utc"],
            "candidate_adapter_path": cycle[
                "candidate_adapter_path"
            ],
        })

        mlflow.log_artifact(str(CYCLES_FILE))

        print(f"{run_type} enregistré.")


# --------------------------------------------------
# 6. Enregistrer l'évaluation finale
# --------------------------------------------------

if not already_imported("FINAL_TEST"):

    with start_imported_run("FINAL_TEST", "FINAL_TEST"):

        mlflow.log_params({
            "model": test_data["model"],
            "test_examples": test_data["test_examples"],
            "adapter": test_data["adapter"],
            "max_observed_length":
                test_data["preparation"]["max_observed_length"],
        })

        mlflow.log_metrics({
            "test_loss":
                test_data["metrics"]["validation_loss"],
            "test_perplexity":
                test_data["metrics"]["perplexity"],
            "supervised_tokens":
                test_data["metrics"]["supervised_tokens"],
            "overlong_count":
                test_data["preparation"]["overlong_count"],
        })

        mlflow.log_artifact(str(TEST_FILE))

        print("FINAL_TEST enregistré.")


# --------------------------------------------------
# 7. Archiver les benchmarks et audits
# --------------------------------------------------

if not already_imported("REPORTS"):

    with start_imported_run("EVALUATION_REPORTS", "REPORTS"):

        for file_path in sorted(METRICS_DIR.iterdir()):

            if file_path.is_file():
                mlflow.log_artifact(
                    str(file_path),
                    artifact_path="source_metrics",
                )

        print("Rapports et benchmarks archivés.")


# --------------------------------------------------
# 8. Résumé
# --------------------------------------------------

print("\n====================================")
print("IMPORTATION MLflow TERMINÉE")
print("====================================")
print(f"Expérience : {EXPERIMENT_NAME}")
print(f"Base de données MLflow : {DB_PATH}")
print("Runs : BASE, CYCLE_01 à CYCLE_05,")
print("       FINAL_TEST et EVALUATION_REPORTS")
